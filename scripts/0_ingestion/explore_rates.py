"""Explores nuScenes mini from the files, without Mosaico: real rates, jitter, gaps.

Produces out/frequenze.csv and out/timeline_<scene>.png (one second of events per sensor).
  python scripts/0_ingestion/explore_rates.py --root ~/data/nuscenes
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mosaico_nuscenes.nusc_io import CAN_MESSAGES, NuScenesMini

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", default="out")
ap.add_argument("--plot-scene", default="scene-0061")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(exist_ok=True)
ds = NuScenesMini(args.root)

rows, stamps = [], {}
for scene in ds.scene_names():
    series = {ch: np.array([r.timestamp_us for r in lst]) for ch, lst in ds.sensor_records(scene).items()}
    for msg in CAN_MESSAGES:
        series[f"can/{msg}"] = np.array([m["utime"] for m in ds.can(scene, msg)])
    series["keyframe (sample)"] = np.array([k["timestamp_us"] for k in ds.keyframes(scene)])
    for name, ts in series.items():
        dt = np.diff(ts) / 1e3
        rows.append({"scene": scene, "stream": name, "n": len(ts), "hz": 1e3 / np.median(dt),
                     "jitter_ms": dt.std(), "gap_max_ms": dt.max()})
    if scene == args.plot_scene:
        stamps = series
    meta = ds.scene_metadata(scene)
    print(f"{scene}  {meta['location']:22s} {meta['description'][:60]}")

df = pd.DataFrame(rows)
df.to_csv(out / "frequenze.csv", index=False)
summary = df.groupby("stream").agg(n_mean=("n", "mean"), hz=("hz", "median"),
                                   jitter_ms=("jitter_ms", "median"), max_gap_ms=("gap_max_ms", "max"))
print("\nSummary over the 10 scenes")
print(summary.round(1).sort_values("hz").to_string())

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [n for n in stamps if n != "can/zoesensors"]
    t0 = stamps["LIDAR_TOP"][0] + 2_000_000          # one second starting at 2 s
    fig, ax = plt.subplots(figsize=(11, 0.32 * len(names) + 1))
    for i, n in enumerate(names):
        ts = (stamps[n] - t0) / 1e3
        ts = ts[(ts >= 0) & (ts <= 1000)]
        ax.plot(ts, np.full(len(ts), i), "|", ms=10, color="#1f5aa6" if not n.startswith("can") else "#b5531c")
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlabel("ms (1 second of the scene)")
    ax.set_title(f"{args.plot_scene}: each tick is a measurement")
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout()
    fig.savefig(out / f"timeline_{args.plot_scene}.png", dpi=130)
    print(f"\nPlot: {out}/timeline_{args.plot_scene}.png")
except ImportError:
    print("(matplotlib not installed: no plot)")
