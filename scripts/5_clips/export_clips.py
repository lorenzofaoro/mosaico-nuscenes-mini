"""Point 5: for each event found by a query, exports an already aligned 5 s clip, ready for ML.

The events come from a catalogue query (mosaico_nuscenes/query_catalog.py) run by mosaicod, for example
"frenate_tutte", "frenate_per_pedone", "pedoni_strisce_auto_in_moto". For each event the client
downloads from the server ONLY the window [t - before, t + after] of LiDAR, camera, vehicle_state and
annotations, and aligns it on a grid anchored to the LiDAR instants (default 10 Hz = one sweep
out of two):
  camera          closest frame (Nearest), with the offset in ms
  vehicle_state   linear interpolation (SyncLinear) from 100 Hz, with the age of the value
  annotations     objects interpolated per instance, in the car frame (x forward, y left)

Output layout (one folder per clip):
  out/clips/<query>/<scene>_<t>s/
    state.parquet      one row per grid instant: time, camera and LiDAR file, vehicle state
    labels.parquet     one row per object and instant: category, instance, x, y, yaw, velocity (ego frame)
    cam/000.jpg ...    aligned CAM_FRONT
    lidar/000.npy ...  N x 4 float32 (x, y, z, intensity) in the sensor frame
    event.json         the event that generated the clip
    manifest.json      query, parameters, sync policies, scene metadata, license
  out/clips/<query>/index.parquet   one row per clip

  python scripts/5_clips/export_clips.py --query frenate_tutte
  python scripts/5_clips/export_clips.py --query pedoni_strisce_auto_in_moto --hz 20
  python scripts/5_clips/export_clips.py --query frenate_tutte --source offline --root ~/data/nuscenes
Then:  python -m mosaico_nuscenes.clip_dataset out/clips/frenate_tutte
"""
import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mosaico_nuscenes import query_catalog as C
from mosaico_nuscenes.nusc_io import NuScenesMini
from mosaico_nuscenes.nusc_map import to_ego
from mosaico_nuscenes.sync_extra import SyncLinear
from mosaico_nuscenes import brake_lib as B
from mosaico_nuscenes.sources import STATE_FIELDS, OfflineSource, ServerSource

ap = argparse.ArgumentParser()
ap.add_argument("--query", default="frenate_tutte", choices=[k for k, v in C.Q.items() if v.product in
                                                             ("brake_events", "ped_crossing_events")])
ap.add_argument("--root", help="needed for --source offline and for the scene metadata")
ap.add_argument("--source", choices=["mosaico", "offline"], default="mosaico")
ap.add_argument("--before", type=float, default=2.5)
ap.add_argument("--after", type=float, default=2.5)
ap.add_argument("--hz", type=float, default=10, help="grid: 20 = every LiDAR sweep, 10 = one out of two")
ap.add_argument("--no-lidar", action="store_true", help="no point clouds (lighter clips)")
ap.add_argument("--max-clips", type=int, default=50)
ap.add_argument("--out", default="out/clips")
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=6726)
args = ap.parse_args()
MS = 1_000_000
nq = C.Q[args.query]
root = Path(args.out) / args.query
if root.exists():
    shutil.rmtree(root)
root.mkdir(parents=True)

ds = NuScenesMini(args.root) if args.root else None
src = ServerSource(args.host, args.port) if args.source == "mosaico" else OfflineSource(ds)


# ------------------------------------------------------------------ 1. events from the query
def events_server():
    topic_name, otype, _ = C.PRODUCTS[nq.product]
    resp = src.client.query(query=C.server_query(args.query))
    out = []
    for item in resp or []:
        sh = src.client.sequence_handler(item.sequence.name)
        scene = item.sequence.name.replace("nuscenes_mini_", "").split("__")[0]
        th = sh.get_topic_handler(next(x for x in sh.topics if x.lstrip("/") == topic_name))
        for topic in item.topics:
            for c in topic.clusterize(clustering_dt_ns=nq.clip_gap_ms * MS):
                for msg in th.get_data_streamer(start_timestamp_ns=c.timerange.start, end_timestamp_ns=c.timerange.end + 1):
                    d = msg.get_data(otype)
                    out.append((scene, msg.timestamp_ns, {k: v for k, v in d.model_dump().items() if k != "header"}))
    return out


def events_offline():
    df = pd.read_csv(C.PRODUCTS[nq.product][2])
    meta = {s: ds.scene_metadata(s) for s in ds.scene_names()}
    ok = pd.Series(True, index=df.index)
    for k, (op, v) in nq.meta.items():
        col = df.scene.map(lambda s: meta[s][k])
        ok &= {"eq": col == v, "gt": col > v, "lt": col < v}[op]
    df = df[ok & nq.offline(df)]
    tcol = "start_ns" if "start_ns" in df else "ts"
    return [(r["scene"], int(r[tcol]), {k: (None if isinstance(v, float) and math.isnan(v) else v)
                                         for k, v in r.items()}) for _, r in df.iterrows()]


t_q = time.time()
events = events_server() if args.source == "mosaico" else events_offline()
# one event per instant (several pedestrians in the same keyframe = a single clip)
seen, uniq = set(), []
for e in sorted(events, key=lambda e: (e[0], e[1])):
    key = (e[0], e[1] // (100 * MS))
    if key not in seen:
        seen.add(key)
        uniq.append(e)
events = uniq[:args.max_clips]
print(f"query '{args.query}' ({nq.title}): {len(events)} events in {time.time() - t_q:.1f}s")

# ------------------------------------------------------------------ 2. one clip per event
cache, index = {}, []
lin = SyncLinear(200 * MS)
for scene, t_ev, info in events:
    t0 = time.time()
    if scene not in cache:
        st_ts, st = src.state(scene)
        cache = {scene: (st_ts, st, src.ego(scene), src.keyframes(scene))}
    st_ts, st, ego, kfs = cache[scene]
    a, b = t_ev - int(args.before * 1e9), t_ev + int(args.after * 1e9)
    name = f"{scene}_{(t_ev - st_ts[0]) / 1e9:04.1f}s"
    d = root / name
    (d / "cam").mkdir(parents=True)

    # grid anchored to the LiDAR
    sweeps = [] if args.no_lidar else src.lidar(scene, a, b)
    if sweeps:
        step = max(1, round(20 / args.hz))
        sweeps = sweeps[::step]
        grid = np.array([t for t, _ in sweeps], np.int64)
        (d / "lidar").mkdir()
    else:
        grid = np.arange(a, b + 1, int(1e9 / args.hz), dtype=np.int64)

    rows = {"timestamp_ns": grid, "t_rel_s": (grid - t_ev) / 1e9}
    # camera: Nearest
    frames = src.frames(scene, a - 100 * MS, b + 100 * MS)
    cam_file, cam_off = [], []
    for i, t in enumerate(grid):
        if frames:
            ft, data = min(frames, key=lambda f: abs(f[0] - t))
            fn = f"cam/{i:03d}.jpg"
            (d / fn).write_bytes(data)
            cam_file.append(fn)
            cam_off.append((ft - t) / 1e6)
        else:
            cam_file.append(None)
            cam_off.append(None)
    rows["cam_file"], rows["cam_offset_ms"] = cam_file, cam_off
    # LiDAR
    lid_file, n_pts = [], []
    for i, (t, pts) in enumerate(sweeps):
        fn = f"lidar/{i:03d}.npy"
        np.save(d / fn, pts)
        lid_file.append(fn)
        n_pts.append(len(pts))
    rows["lidar_file"] = lid_file or [None] * len(grid)
    rows["lidar_points"] = n_pts or [0] * len(grid)
    # vehicle_state: Linear from 100 Hz
    for k in STATE_FIELDS:
        vals = st[k].astype(float)
        rows[k] = np.array([np.nan if x is None else x for x in lin.apply(grid, st_ts, vals)], float)
    i_prev = np.searchsorted(st_ts, grid, side="right") - 1
    rows["state_age_ms"] = np.where(i_prev >= 0, (grid - st_ts[np.clip(i_prev, 0, None)]) / 1e6, np.nan)
    # ego pose (for those who want to bring everything back to the map frame)
    poses = [ego.at(int(t)) for t in grid]
    rows["ego_x"], rows["ego_y"], rows["ego_yaw"] = zip(*poses)
    pd.DataFrame(rows).to_parquet(d / "state.parquet")

    # annotations in the ego frame, interpolated on each grid instant
    lab = []
    for i, t in enumerate(grid):
        x, y, yaw = poses[i]
        for tok, o in B.objects_at(kfs, int(t)).items():
            ex, ey = to_ego(o["x"], o["y"], (x, y), yaw)
            if abs(ex) > 60 or abs(ey) > 60:
                continue
            vx, vy = o.get("vx"), o.get("vy")
            c, s_ = math.cos(yaw), math.sin(yaw)
            lab.append({"frame": i, "timestamp_ns": int(t), "instance_token": tok, "category": o["category"],
                        "attribute": o.get("attribute", ""), "x": ex, "y": ey,
                        "yaw": (o.get("yaw", 0.0) - yaw + math.pi) % (2 * math.pi) - math.pi,
                        "length": o.get("length"), "width": o.get("width"), "height": o.get("height"),
                        "vx": None if vx is None or vx != vx else c * vx + s_ * vy,
                        "vy": None if vy is None or vy != vy else -s_ * vx + c * vy})
    pd.DataFrame(lab).to_parquet(d / "labels.parquet")

    if ds:
        meta = ds.scene_metadata(scene)
    else:                                   # from the server: metadata of the base sequence
        meta = dict(src.client.sequence_handler(f"nuscenes_mini_{scene}").user_metadata or {})
    (d / "event.json").write_text(json.dumps({"scene": scene, "timestamp_ns": int(t_ev), "query": args.query,
                                              "event": info}, indent=2, default=str))
    (d / "manifest.json").write_text(json.dumps({
        "query": args.query, "query_title": nq.title, "source": args.source,
        "window_s": [-args.before, args.after], "grid": "LiDAR instants" if sweeps else f"uniform {args.hz:g} Hz",
        "grid_hz": args.hz, "sync": {"camera": "nearest", "vehicle_state": "linear (max gap 200 ms)",
                                     "annotations": "linear interpolation per instance between 2 Hz keyframes"},
        "frames": {"state/labels": "ego: x forward, y left (rear axle)", "lidar": "LIDAR_TOP sensor"},
        "scene_metadata": meta,
        "license": "nuScenes CC BY-NC-SA 4.0: non-commercial use only, do not redistribute the data"},
        indent=2, default=str))
    size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e6
    index.append({"clip": name, "scene": scene, "timestamp_ns": int(t_ev), "n_frames": len(grid),
                  "n_lidar": len(sweeps), "n_cam": sum(f is not None for f in cam_file),
                  "n_labels": len(lab), "size_mb": round(size, 1), "export_s": round(time.time() - t0, 1),
                  "cause": info.get("cause_main", ""), **{k: meta.get(k) for k in ("city", "is_night", "is_rain")}})
    print(f"  {name}: {len(grid)} instants, {len(sweeps)} LiDAR sweeps, {index[-1]['n_cam']} frames, "
          f"{len(lab)} labels, {size:.1f} MB in {index[-1]['export_s']}s")

idx = pd.DataFrame(index)
idx.to_parquet(root / "index.parquet")
if len(idx):
    print(f"\n{len(idx)} clips in {root}/, {idx.size_mb.sum():.0f} MB total, "
          f"{idx.export_s.mean():.1f} s per clip")
