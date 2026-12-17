"""Aligns the sensors of a nuScenes scene with SyncTransformer and compares the policies.

Data source:
  --source mosaico  reads from Mosaico with DataFrameExtractor (after scripts/0_ingestion/ingest.py)
  --source offline  builds the same DataFrame from the files, without a server
The two sources must give identical numbers: this is the test that Mosaico does not alter timestamps.

Three experiments:
  A. Uniform grid (10/12/20 Hz) x policies: % of gaps and "age" of the value used.
  B. Reconstruction: 50 Hz CAN speed downsampled to 2 Hz, then realigned with each
     policy and compared with the full signal (RMSE), also while braking only.
  C. Official reference: grid anchored to the LiDAR keyframes (2 Hz); which CAM_FRONT
     frame does each policy pick, compared with the one picked by nuScenes?

Example:
  python scripts/0_ingestion/alignment_experiments.py --root ~/data/nuscenes --scene scene-0061 --source offline
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from mosaicolabs.ml import DataFrameExtractor, SyncAsOf, SyncDrop, SyncHold, SyncTransformer

from mosaico_nuscenes.nusc_io import NuScenesMini
from mosaico_nuscenes.sync_extra import SyncLinear, SyncNearest

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--scene", default="scene-0061")
ap.add_argument("--source", choices=["mosaico", "offline"], default="mosaico")
ap.add_argument("--fps", type=float, nargs="*", default=[10, 12, 20])
ap.add_argument("--out", default="out")
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=6726)
args = ap.parse_args()
out = Path(args.out)
out.mkdir(exist_ok=True)

# topics to align: all CAN messages, the annotations, the pose (= LiDAR instants) and two cameras
TOPICS = ["can/imu", "can/pose", "can/steer", "can/vehicle_monitor", "ann/pedestrians",
          "ego/pose", "cam/CAM_FRONT", "cam/CAM_BACK"]
# value columns we keep (suffix after "<topic>.<tag>.")
VALUES = {
    "can/imu": ["acceleration.x"],
    "can/pose": ["velocity.linear.x", "acceleration.linear.x"],
    "can/steer": ["value"],
    "can/vehicle_monitor": ["vehicle_speed", "brake"],
    "ann/pedestrians": ["min_distance_m"],
}


def sparse_from_mosaico(scene: str) -> pd.DataFrame:
    from mosaicolabs import MosaicoClient
    with MosaicoClient.connect(args.host, args.port) as client:
        sh = client.sequence_handler(f"nuscenes_mini_{scene}")
        topics = [t for t in sh.topics if t.lstrip("/") in TOPICS]      # with --light CAM_BACK and LiDAR are missing
        # window_sec=60 > scene duration: a single chunk, so SyncNearest/SyncLinear can see the future
        chunks = DataFrameExtractor(sh).to_pandas_chunks(topics=topics, window_sec=60)
        return pd.concat([slim(c) for c in chunks], ignore_index=True)


def sparse_offline(ds: NuScenesMini, scene: str) -> pd.DataFrame:
    """Same DataFrame as DataFrameExtractor, but from the files: Message -> Arrow -> flatten."""
    from mosaico_nuscenes.nusc_messages import build_topics
    ex = DataFrameExtractor.__new__(DataFrameExtractor)   # only _flatten_and_filter is needed
    ex._timestamp_column_name = "timestamp_ns"
    parts = []
    for spec in build_topics(ds, scene, cameras=["CAM_FRONT", "CAM_BACK"], radars=[], lidar=False):
        if spec.name not in TOPICS:
            continue
        batches = [m._to_pa_record_batch() for m in spec.messages()]
        batch = pa.Table.from_batches(batches).combine_chunks().to_batches()[0]
        parts.append(slim(ex._flatten_and_filter(batch, spec.name, spec.ontology.__ontology_tag__)))
    return pd.concat(parts, ignore_index=True).sort_values("timestamp_ns", kind="stable")


def slim(df: pd.DataFrame) -> pd.DataFrame:
    """Keeps the timestamp, the chosen values and, for each topic, the measurement instant from the Header."""
    df = df.rename(columns=lambda c: c.lstrip("/"))   # the server returns topics with a leading "/"
    keep = {"timestamp_ns": df["timestamp_ns"].astype("int64")}
    for topic in TOPICS:
        cols = [c for c in df.columns if c.startswith(topic + ".")]
        if not cols:
            continue
        sec = next(c for c in cols if c.endswith("header.timestamp.seconds"))
        nsec = next(c for c in cols if c.endswith("header.timestamp.nanoseconds"))
        # explicit int64: seconds is int32 and multiplied by 1e9 it would overflow
        has = df[sec].notna()
        stamp = pd.Series(pd.NA, index=df.index, dtype="Int64")
        stamp[has] = df.loc[has, sec].astype("int64") * 1_000_000_000 + df.loc[has, nsec].astype("int64")
        keep[f"{topic}|t_ns"] = stamp
        for v in VALUES.get(topic, []):
            col = next(c for c in cols if c.endswith("." + v))
            keep[f"{topic}|{v}"] = df[col]
    return pd.DataFrame(keep)


ds = NuScenesMini(args.root)
sparse = sparse_from_mosaico(args.scene) if args.source == "mosaico" else sparse_offline(ds, args.scene)
sparse = sparse.sort_values("timestamp_ns", kind="stable").reset_index(drop=True)
sparse.to_parquet(out / f"sparse_{args.scene}_{args.source}.parquet")
t0 = int(sparse["timestamp_ns"].iloc[0])
print(f"{args.scene} ({args.source}): {len(sparse)} sparse rows, "
      f"{(sparse['timestamp_ns'].iloc[-1] - t0) / 1e9:.1f} s, {sparse.shape[1] - 1} columns")

# real rate of each topic
print("\nMeasured rates")
for c in [c for c in sparse.columns if c.endswith("|t_ns")]:
    ts = sparse[c].dropna().to_numpy(np.int64)
    dt = np.diff(ts) / 1e6
    print(f"  {c[:-5]:22s} {len(ts):5d} msg  median {1e3 / np.median(dt):6.1f} Hz  "
          f"jitter (std) {dt.std():5.1f} ms  max gap {dt.max():6.0f} ms")


def policies(period_ns: int):
    return {
        "Hold": SyncHold(),
        "AsOf(1.5T)": SyncAsOf(int(1.5 * period_ns)),
        "Drop(T)": SyncDrop(period_ns),
        "Nearest(T/2)": SyncNearest(period_ns // 2),
        "Linear(1s)": SyncLinear(1_000_000_000),
    }


# ------------------------------------------------------------------ A. uniform grid
rows = []
for fps in args.fps:
    period = int(1e9 / fps)
    for pname, pol in policies(period).items():
        dense = SyncTransformer(target_fps=fps, policy=pol).fit(sparse).transform(sparse)
        if pname == "Hold" and fps == args.fps[0]:
            dense.to_parquet(out / f"dense_{args.scene}_{fps:g}hz_{pname}.parquet")
        for c in [c for c in dense.columns if c.endswith("|t_ns")]:
            used = pd.array(dense[c].tolist(), dtype="Int64")
            age_ms = pd.Series((dense["timestamp_ns"].to_numpy() - used), dtype="Float64") / 1e6
            rows.append({"fps": fps, "policy": pname, "topic": c[:-5],
                         "nan_%": 100 * used.isna().mean(),
                         "age_mean_ms": age_ms.mean(), "age_p95_ms": age_ms.quantile(0.95),
                         "age_absmax_ms": age_ms.abs().max()})
A = pd.DataFrame(rows)
A.to_csv(out / f"A_griglia_{args.scene}.csv", index=False)
print("\nA. % of gaps per topic (rows = policy, columns = topic), grid", args.fps[0], "Hz")
print(A[A.fps == args.fps[0]].pivot(index="policy", columns="topic", values="nan_%").round(0).to_string())
print("\nA. mean age of the value used (ms; negative = sample taken from the future)")
print(A[A.fps == args.fps[0]].pivot(index="policy", columns="topic", values="age_mean_ms").round(0).to_string())

# ------------------------------------------------------------------ B. reconstruction
col_v, col_a = "can/pose|velocity.linear.x", "can/pose|acceleration.linear.x"
full = sparse[["timestamp_ns", col_v, col_a]].dropna()
ts_full = full["timestamp_ns"].to_numpy(np.int64)
v_full = full[col_v].to_numpy(float) * 3.6
a_full = full[col_a].to_numpy(float)
# simulate a slow sensor: one sample every 500 ms (like vehicle_monitor)
keep = np.searchsorted(ts_full, np.arange(ts_full[0], ts_full[-1], 500_000_000))
ts_slow, v_slow = ts_full[keep], v_full[keep]
grid = ts_full[(ts_full >= ts_slow[0]) & (ts_full <= ts_slow[-1])]   # evaluate on the 50 Hz instants
truth = np.interp(grid, ts_full, v_full)
brk = np.interp(grid, ts_full, a_full) < -1.0                         # deceleration > 1 m/s^2
rows = []
for pname, pol in policies(500_000_000).items():
    est = pd.to_numeric(pd.Series(pol.apply(grid, ts_slow, v_slow)), errors="coerce").to_numpy()
    err = est - truth
    rows.append({"policy": pname, "coverage_%": 100 * np.isfinite(est).mean(),
                 "RMSE_kmh": np.sqrt(np.nanmean(err ** 2)),
                 "RMSE_braking_kmh": np.sqrt(np.nanmean(err[brk] ** 2)) if brk.any() else np.nan,
                 "max_error_kmh": np.nanmax(np.abs(err))})
B = pd.DataFrame(rows)
B.to_csv(out / f"B_ricostruzione_{args.scene}.csv", index=False)
print(f"\nB. Speed 50 Hz -> 2 Hz -> realigned ({brk.sum()} braking instants out of {len(grid)})")
print(B.round(2).to_string(index=False))
# real comparison: vehicle_monitor (2 Hz, from the wheels) vs CAN pose (50 Hz)
vm = sparse[["timestamp_ns", "can/vehicle_monitor|vehicle_speed"]].dropna()
if len(vm):
    ref = np.interp(vm["timestamp_ns"], ts_full, v_full)
    d = vm["can/vehicle_monitor|vehicle_speed"].to_numpy(float) - ref
    print(f"   vehicle_monitor vs pose at the same instants: mean offset {d.mean():+.2f} km/h, "
          f"std {d.std():.2f} km/h")

# ------------------------------------------------------------------ C. official keyframes
kf = pd.DataFrame(ds.keyframes(args.scene))
lidar_grid = kf["LIDAR_TOP"].to_numpy(np.int64) * 1000
official = kf["CAM_FRONT"].to_numpy(np.int64) * 1000
cam = sparse["cam/CAM_FRONT|t_ns"].dropna().to_numpy(np.int64)
offs = (official - lidar_grid) / 1e6
print(f"\nC. {len(kf)} keyframes. Official CAM_FRONT - LiDAR: mean {offs.mean():+.1f} ms, "
      f"min {offs.min():+.1f}, max {offs.max():+.1f}")
rows = []
for pname, pol in policies(83_000_000).items():       # camera period ~83 ms
    if pname.startswith("Linear"):
        continue                                       # meaningless on an image
    chosen = pd.array(list(pol.apply(lidar_grid, cam, cam)), dtype="Int64")
    same = ((chosen - official).abs() < 1_000).fillna(False).to_numpy(bool)   # 1 us tolerance
    gap = pd.Series(chosen - lidar_grid, dtype="Float64").abs() / 1e6
    rows.append({"policy": pname, "same_as_nuScenes_%": 100 * same.mean(),
                 "mean_offset_ms": gap.mean(), "gaps": int(chosen.isna().sum())})
C = pd.DataFrame(rows)
C.to_csv(out / f"C_keyframe_{args.scene}.csv", index=False)
print(C.round(1).to_string(index=False))
print(f"\nFiles in {out}/")
