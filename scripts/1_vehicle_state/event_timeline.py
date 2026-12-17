"""Timeline of an event: each tick is a measurement, then the same sensors realigned on a grid.

Plot 1 (native): one tick for each measurement of each sensor, at its original instants.
Plot 2 (grid): the same sensors realigned at --hz (default 10 Hz) with SyncHold; the colour
of the tick is the age of the value used (how old the sample that Hold "drags" onto that tick is).
At the bottom of both: "pedal pressed" = calibrated brake > --bar (from the ~1 kHz pedal sensor)
and, for comparison, the same from the old 2 Hz vehicle_monitor.

Times are in seconds from the start of vehicle_state (the same zero as scripts/1_vehicle_state/query_vehicle_state.py).
Uses the timestamps of the files: scripts/0_ingestion/verify_ingest.py showed they are identical to those on the server.

  python scripts/1_vehicle_state/event_timeline.py --root ~/data/nuscenes --scene scene-1100 --start 3 --dur 5
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mosaicolabs.ml import SyncHold

from mosaico_nuscenes.nusc_io import NuScenesMini, RADARS
from mosaico_nuscenes import vehicle_state_lib as L

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--scene", default="scene-1100")
ap.add_argument("--start", type=float, default=3.0, help="s from the start of vehicle_state")
ap.add_argument("--dur", type=float, default=5.0)
ap.add_argument("--hz", type=float, default=10)
ap.add_argument("--bar", type=float, default=5.0)
ap.add_argument("--out", default="out")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(exist_ok=True)

ds = NuScenesMini(args.root)
scenes = ds.scene_names()
sig = {s: L.load_offline(ds, s) for s in scenes}
veh = {s: ds.scene_metadata(s)["vehicle"] for s in scenes}
cal = L.calibrate(sig, veh)[veh[args.scene]]
S = sig[args.scene]
origin = max(S[n].ts[0] for n in L.FAST)                 # = first tick of vehicle_state
a = origin + int(args.start * 1e9)
b = a + int(args.dur * 1e9)

# ------------------------------------------------------------------ native instants per row
recs = ds.sensor_records(args.scene)
rows = {"ann/objects (keyframe 2 Hz)": np.array([k["timestamp_us"] for k in ds.keyframes(args.scene)]) * 1000}
for name, key in (("can/vehicle_monitor", "vm"), ("can/wheels", "wheels"), ("can/steer", "steer"),
                  ("can/pose", "pose"), ("can/imu", "imu"), ("can/pedals", "pedals")):
    rows[name] = S[key].ts
for ch in ["CAM_FRONT", "LIDAR_TOP"] + RADARS:
    if ch in recs:
        rows[ch] = np.array([r.timestamp_us for r in recs[ch]]) * 1000

# pedal pressed: calibrated brake > threshold, from the pedal sensor (10 ms average) and from vehicle_monitor
ped = S["pedals"]
raw = L.box_average(ped.ts, ped.val["brake_sensor"], 10_000_000)
bar_ped = cal["brake_gain"] * raw + cal["brake_offset"]
on_ped = bar_ped > args.bar
vm = S["vm"]
on_vm = vm.val["brake"] > args.bar


def spans(ts, on, hold_to_next=False):
    """Intervals [start, end] where on is true (for slow signals: up to the next sample)."""
    out, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and on[j]:
                j += 1
            end = ts[j] if (hold_to_next and j < len(ts)) else ts[j - 1]
            out.append((ts[i], end))
            i = j
        else:
            i += 1
    return out


def to_s(t):
    return (np.asarray(t) - origin) / 1e9


def draw_flags(ax, y0, ped_spans, vm_spans):
    for (s, e) in ped_spans:
        ax.broken_barh([(to_s(s), to_s(e) - to_s(s))], (y0 - 0.35, 0.7), color="#c62828")
    for (s, e) in vm_spans:
        ax.broken_barh([(to_s(s), to_s(e) - to_s(s))], (y0 + 1 - 0.35, 0.7), color="#ef9a9a")


names = list(rows)
labels = names + [f"vehicle_monitor: brake > {args.bar:g} bar (2 Hz)", f"PEDAL PRESSED (> {args.bar:g} bar, ~1 kHz)"]
H = 0.34 * len(labels) + 1.3

# ------------------------------------------------------------------ plot 1: native
fig, ax = plt.subplots(figsize=(13, H))
for i, n in enumerate(names):
    t = rows[n][(rows[n] >= a) & (rows[n] <= b)]
    ax.plot(to_s(t), np.full(len(t), len(labels) - 1 - i), "|", ms=9 if n != "can/pedals" else 7,
            mew=1 if n != "can/pedals" else 0.3, color="#b5531c" if n.startswith(("can", "ann")) else "#1f5aa6")
draw_flags(ax, 0, spans(ped.ts, on_ped), spans(vm.ts, on_vm, hold_to_next=True))
ax.set_yticks(range(len(labels)), labels[::-1], fontsize=8)
ax.set_xlim(args.start, args.start + args.dur)
ax.set_xlabel("s from the start of vehicle_state")
ax.set_title(f"{args.scene}: each tick is a native measurement ({args.dur:g} s, brake > {args.bar:g} bar in red)")
ax.grid(axis="x", alpha=.3)
fig.tight_layout()
f1 = out / f"timeline_{args.scene}_nativa.png"
fig.savefig(f1, dpi=120)
plt.close(fig)

# ------------------------------------------------------------------ plot 2: grid at --hz with Hold
grid = np.arange(origin, b + 1, int(1e9 / args.hz), dtype=np.int64)
grid = grid[grid >= a]
fig, ax = plt.subplots(figsize=(13, H))
cmap = plt.get_cmap("viridis_r")
vmax = 600
for i, n in enumerate(names):
    ts = rows[n]
    age = L.age_ms(grid, ts)
    ok = ~np.isnan(age)
    sc = ax.scatter(to_s(grid[ok]), np.full(ok.sum(), len(labels) - 1 - i), marker="|", s=160, linewidths=2,
                    c=np.clip(age[ok], 0, vmax), cmap=cmap, vmin=0, vmax=vmax)
# pedal and vehicle_monitor seen from the grid: Hold of the last sample
ped_g = np.array([x is not None and x > args.bar for x in SyncHold().apply(grid, ped.ts, bar_ped)])
vm_g = np.array([x is not None and x > args.bar for x in SyncHold().apply(grid, vm.ts, vm.val["brake"])])
step = int(1e9 / args.hz)
draw_flags(ax, 0, [(s, e + step) for s, e in spans(grid, ped_g)], [(s, e + step) for s, e in spans(grid, vm_g)])
labels2 = names + [f"vehicle_monitor: brake > {args.bar:g} bar (Hold at {args.hz:g} Hz)",
                   f"PEDAL PRESSED (> {args.bar:g} bar, Hold at {args.hz:g} Hz)"]
ax.set_yticks(range(len(labels2)), labels2[::-1], fontsize=8)
ax.set_xlim(args.start, args.start + args.dur)
ax.set_xlabel("s from the start of vehicle_state")
ax.set_title(f"{args.scene}: all sensors realigned at {args.hz:g} Hz (SyncHold) · colour = age of the value used")
ax.grid(axis="x", alpha=.3)
cb = fig.colorbar(sc, ax=ax, pad=0.01)
cb.set_label("age of the sample (ms)")
fig.tight_layout()
f2 = out / f"timeline_{args.scene}_{args.hz:g}hz.png"
fig.savefig(f2, dpi=120)
plt.close(fig)

# numeric summary
print(f"{args.scene}, window {args.start:g}-{args.start + args.dur:g} s")
for n in names:
    k = ((rows[n] >= a) & (rows[n] <= b)).sum()
    age = L.age_ms(grid, rows[n])
    print(f"  {n:28s} {k:5d} native samples   mean age on the grid {np.nanmean(age):6.1f} ms  max {np.nanmax(age):6.1f} ms")
for lab, sp in (("pedal (~1 kHz)", spans(ped.ts, on_ped)), ("vehicle_monitor (2 Hz)", spans(vm.ts, on_vm, True))):
    sp = [(s, e) for s, e in sp if e >= a and s <= b]
    print(f"  brake > {args.bar:g} bar according to {lab:24s}: " + ", ".join(f"{to_s(s):.2f}-{to_s(e):.2f} s" for s, e in sp))
print(f"saved {f1} and {f2}")
