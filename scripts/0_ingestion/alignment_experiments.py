"""Allinea i sensori di una scena nuScenes con SyncTransformer e confronta le politiche.

Fonte dei dati:
  --source mosaico  legge da Mosaico con DataFrameExtractor (dopo scripts/0_ingestion/ingest.py)
  --source offline  costruisce lo stesso DataFrame dai file, senza server
Le due fonti devono dare numeri identici: è il test che Mosaico non altera i tempi.

Tre esperimenti:
  A. Griglia uniforme (10/12/20 Hz) x politiche: % di buchi e "età" del valore usato.
  B. Ricostruzione: velocità CAN 50 Hz sottocampionata a 2 Hz, poi riallineata con ogni
     politica e confrontata con il segnale completo (RMSE), anche solo in frenata.
  C. Riferimento ufficiale: griglia ancorata ai keyframe LiDAR (2 Hz); quale frame di
     CAM_FRONT sceglie ogni politica rispetto a quello scelto da nuScenes?

Esempio:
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

# topic da allineare: tutti i CAN, le annotazioni, la posa (= istanti LiDAR) e due camere
TOPICS = ["can/imu", "can/pose", "can/steer", "can/vehicle_monitor", "ann/pedestrians",
          "ego/pose", "cam/CAM_FRONT", "cam/CAM_BACK"]
# colonne di valore che teniamo (suffisso dopo "<topic>.<tag>.")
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
        topics = [t for t in sh.topics if t.lstrip("/") in TOPICS]      # con --light mancano CAM_BACK e LiDAR
        # window_sec=60 > durata della scena: un solo chunk, così SyncNearest/SyncLinear vedono il futuro
        chunks = DataFrameExtractor(sh).to_pandas_chunks(topics=topics, window_sec=60)
        return pd.concat([slim(c) for c in chunks], ignore_index=True)


def sparse_offline(ds: NuScenesMini, scene: str) -> pd.DataFrame:
    """Stesso DataFrame di DataFrameExtractor, ma dai file: Message -> Arrow -> flatten."""
    from mosaico_nuscenes.nusc_messages import build_topics
    ex = DataFrameExtractor.__new__(DataFrameExtractor)   # serve solo _flatten_and_filter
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
    """Tiene timestamp, i valori scelti e, per ogni topic, l'istante di misura dall'Header."""
    df = df.rename(columns=lambda c: c.lstrip("/"))   # il server restituisce i topic con "/" iniziale
    keep = {"timestamp_ns": df["timestamp_ns"].astype("int64")}
    for topic in TOPICS:
        cols = [c for c in df.columns if c.startswith(topic + ".")]
        if not cols:
            continue
        sec = next(c for c in cols if c.endswith("header.timestamp.seconds"))
        nsec = next(c for c in cols if c.endswith("header.timestamp.nanoseconds"))
        # int64 esplicito: seconds è int32 e moltiplicato per 1e9 andrebbe in overflow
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
print(f"{args.scene} ({args.source}): {len(sparse)} righe sparse, "
      f"{(sparse['timestamp_ns'].iloc[-1] - t0) / 1e9:.1f} s, {sparse.shape[1] - 1} colonne")

# frequenza reale di ogni topic
print("\nFrequenze misurate")
for c in [c for c in sparse.columns if c.endswith("|t_ns")]:
    ts = sparse[c].dropna().to_numpy(np.int64)
    dt = np.diff(ts) / 1e6
    print(f"  {c[:-5]:22s} {len(ts):5d} msg  mediana {1e3 / np.median(dt):6.1f} Hz  "
          f"jitter (std) {dt.std():5.1f} ms  buco max {dt.max():6.0f} ms")


def policies(period_ns: int):
    return {
        "Hold": SyncHold(),
        "AsOf(1.5T)": SyncAsOf(int(1.5 * period_ns)),
        "Drop(T)": SyncDrop(period_ns),
        "Nearest(T/2)": SyncNearest(period_ns // 2),
        "Linear(1s)": SyncLinear(1_000_000_000),
    }


# ------------------------------------------------------------------ A. griglia uniforme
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
print("\nA. % di buchi per topic (righe = politica, colonne = topic), griglia", args.fps[0], "Hz")
print(A[A.fps == args.fps[0]].pivot(index="policy", columns="topic", values="nan_%").round(0).to_string())
print("\nA. età media del valore usato (ms; negativo = campione preso dal futuro)")
print(A[A.fps == args.fps[0]].pivot(index="policy", columns="topic", values="age_mean_ms").round(0).to_string())

# ------------------------------------------------------------------ B. ricostruzione
col_v, col_a = "can/pose|velocity.linear.x", "can/pose|acceleration.linear.x"
full = sparse[["timestamp_ns", col_v, col_a]].dropna()
ts_full = full["timestamp_ns"].to_numpy(np.int64)
v_full = full[col_v].to_numpy(float) * 3.6
a_full = full[col_a].to_numpy(float)
# simulo un sensore lento: un campione ogni 500 ms (come vehicle_monitor)
keep = np.searchsorted(ts_full, np.arange(ts_full[0], ts_full[-1], 500_000_000))
ts_slow, v_slow = ts_full[keep], v_full[keep]
grid = ts_full[(ts_full >= ts_slow[0]) & (ts_full <= ts_slow[-1])]   # valuto sugli istanti a 50 Hz
truth = np.interp(grid, ts_full, v_full)
brk = np.interp(grid, ts_full, a_full) < -1.0                         # decelerazione > 1 m/s^2
rows = []
for pname, pol in policies(500_000_000).items():
    est = pd.to_numeric(pd.Series(pol.apply(grid, ts_slow, v_slow)), errors="coerce").to_numpy()
    err = est - truth
    rows.append({"policy": pname, "copertura_%": 100 * np.isfinite(est).mean(),
                 "RMSE_kmh": np.sqrt(np.nanmean(err ** 2)),
                 "RMSE_frenata_kmh": np.sqrt(np.nanmean(err[brk] ** 2)) if brk.any() else np.nan,
                 "errore_max_kmh": np.nanmax(np.abs(err))})
B = pd.DataFrame(rows)
B.to_csv(out / f"B_ricostruzione_{args.scene}.csv", index=False)
print(f"\nB. Velocità 50 Hz -> 2 Hz -> riallineata ({brk.sum()} istanti in frenata su {len(grid)})")
print(B.round(2).to_string(index=False))
# confronto reale: vehicle_monitor (2 Hz, dalle ruote) contro posa CAN (50 Hz)
vm = sparse[["timestamp_ns", "can/vehicle_monitor|vehicle_speed"]].dropna()
if len(vm):
    ref = np.interp(vm["timestamp_ns"], ts_full, v_full)
    d = vm["can/vehicle_monitor|vehicle_speed"].to_numpy(float) - ref
    print(f"   vehicle_monitor vs pose agli stessi istanti: scarto medio {d.mean():+.2f} km/h, "
          f"std {d.std():.2f} km/h")

# ------------------------------------------------------------------ C. keyframe ufficiali
kf = pd.DataFrame(ds.keyframes(args.scene))
lidar_grid = kf["LIDAR_TOP"].to_numpy(np.int64) * 1000
official = kf["CAM_FRONT"].to_numpy(np.int64) * 1000
cam = sparse["cam/CAM_FRONT|t_ns"].dropna().to_numpy(np.int64)
offs = (official - lidar_grid) / 1e6
print(f"\nC. {len(kf)} keyframe. CAM_FRONT ufficiale - LiDAR: media {offs.mean():+.1f} ms, "
      f"min {offs.min():+.1f}, max {offs.max():+.1f}")
rows = []
for pname, pol in policies(83_000_000).items():       # periodo camera ~83 ms
    if pname.startswith("Linear"):
        continue                                       # non ha senso su un'immagine
    chosen = pd.array(list(pol.apply(lidar_grid, cam, cam)), dtype="Int64")
    same = ((chosen - official).abs() < 1_000).fillna(False).to_numpy(bool)   # tolleranza 1 us
    gap = pd.Series(chosen - lidar_grid, dtype="Float64").abs() / 1e6
    rows.append({"policy": pname, "uguale_a_nuScenes_%": 100 * same.mean(),
                 "scarto_medio_ms": gap.mean(), "buchi": int(chosen.isna().sum())})
C = pd.DataFrame(rows)
C.to_csv(out / f"C_keyframe_{args.scene}.csv", index=False)
print(C.round(1).to_string(index=False))
print(f"\nFile in {out}/")
