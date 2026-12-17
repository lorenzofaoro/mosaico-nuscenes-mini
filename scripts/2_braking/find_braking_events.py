"""Point 2: braking events found by the server and candidate cause from map and 3D annotations.

1. The braking events are found by mosaicod: queries on vehicle_state (point 1) with
     accel_x < --decel  AND  speed_mps > --v-min      (also regenerative braking, without pedal)
     brake_bar > --brake AND  speed_mps > --v-min     (pedal)
   and server-side clusterize. The speed threshold excludes the stopped car with the foot on the brake
   (scene-1100) and the automatic brake hold (scene-0553).
2. For each braking event the client downloads only what it needs: vehicle_state, ego/pose and ann/objects
   of the scene, the CAM_FRONT frame at the start of braking. The map is local (static).
3. Assigns the candidate cause (mosaico_nuscenes/brake_lib.py) and writes the results to Mosaico as the topic
   events/brake in the sequence nuscenes_mini_<scene>__brake_events (rebuilt with --replace).
4. Saves out/frenate/eventi_<source>.csv, cause.png and one image per event: frames, top view, signals.

  python scripts/2_braking/find_braking_events.py --root ~/data/nuscenes
  python scripts/2_braking/find_braking_events.py --root ~/data/nuscenes --decel -1.5 --replace
  python scripts/2_braking/find_braking_events.py --root ~/data/nuscenes --source offline --no-write   # same logic from the files
"""
import argparse
import io
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from mosaico_nuscenes.nusc_io import LIDAR, NuScenesMini
from mosaico_nuscenes.ontology_nuscenes import AnnotatedObjects, BrakeEvent, VehicleMonitorV2  # before reading from the server
from mosaico_nuscenes.nusc_map import NuScenesMap, corridor_polygon, yaw_from_quat_wxyz
from mosaico_nuscenes import brake_lib as B

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--source", choices=["mosaico", "offline"], default="mosaico")
for f, d in vars(B.Params()).items():
    ap.add_argument("--" + f.replace("_", "-"), type=type(d), default=d)
ap.add_argument("--no-write", action="store_true")
ap.add_argument("--replace", action="store_true")
ap.add_argument("--no-plots", action="store_true")
ap.add_argument("--out", default="out/frenate")
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=6726)
args = ap.parse_args()
P = B.Params(**{f: getattr(args, f) for f in vars(B.Params())})
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
MS = 1_000_000

ds = NuScenesMini(args.root)
scenes = ds.scene_names()
maps = {}


def scene_map(scene):
    loc = ds.scene_metadata(scene)["location"]
    if loc not in maps:
        maps[loc] = NuScenesMap(args.root, loc)
    return maps[loc]


# ================================================================== sources (mosaico_nuscenes/sources.py)
from mosaico_nuscenes.sources import OfflineSource, ServerSource


class Offline(OfflineSource):
    def events(self):
        out = {}
        for s, d in self.st.items():
            ts, v = d.timestamp_ns.to_numpy(), d.speed_mps.to_numpy()
            a = B.intervals_from_mask(ts, (d.accel_x.to_numpy() < P.decel) & (v > P.v_min), P.gap_ms * MS)
            b = B.intervals_from_mask(ts, (d.brake_bar.to_numpy() > P.brake_bar) & (v > P.v_min), P.gap_ms * MS)
            out[s] = B.merge(a + b, P.gap_ms * MS)
        return out


class Server(ServerSource):
    def events(self):
        """The two queries run on mosaicod; only the intervals reach the client."""
        from mosaicolabs import Query, QueryOntologyCatalog, QuerySequence
        VS = VehicleMonitorV2
        conds = {"deceleration": [VS.Q.accel_x.lt(P.decel), VS.Q.speed_mps.gt(P.v_min)],
                 "pedal": [VS.Q.brake_bar.gt(P.brake_bar), VS.Q.speed_mps.gt(P.v_min)]}
        found = {s: [] for s in scenes}
        for name, exprs in conds.items():
            cat = QueryOntologyCatalog()
            for e in exprs:
                cat = cat.with_expression(e)
            resp = self.client.query(query=Query(
                QuerySequence().with_name_match("nuscenes_mini_*__vehicle_state"), cat))
            n = 0
            for item in resp or []:
                s = item.sequence.name.replace("nuscenes_mini_", "").replace("__vehicle_state", "")
                for topic in item.topics:
                    for c in topic.clusterize(clustering_dt_ns=P.gap_ms * MS):
                        found[s].append((c.timerange.start, c.timerange.end))
                        n += 1
            print(f"server-side query '{name}': {n} intervals")
        return {s: B.merge(v, P.gap_ms * MS) for s, v in found.items()}


src = Server(args.host, args.port) if args.source == "mosaico" else Offline(ds)

# ================================================================== events and causes
intervals = src.events()
events, ctx = [], {}
for s in scenes:
    ivs = [(a, b) for a, b in intervals.get(s, []) if (b - a) / 1e9 >= P.min_dur_s]
    if not ivs:
        continue
    st_ts, st = src.state(s)
    ego, kfs, m = src.ego(s), src.keyframes(s), scene_map(s)
    speed_at = lambda t, st_ts=st_ts, st=st: float(np.interp(t, st_ts, st["speed_mps"]))
    for a, b in ivs:
        ev = B.describe_state(B.Event(s, int(a), int(b)), st_ts, st)
        ev = B.assign_cause(ev, ego, kfs, m, speed_at, P)
        events.append(ev)
        ctx[id(ev)] = (st_ts, st, ego, kfs, m)

rows = []
for ev in events:
    st_ts = ctx[id(ev)][0]
    r = {k: v for k, v in asdict(ev).items() if k not in ("causes", "dist")}
    r["t_start_s"] = round((ev.start_ns - st_ts[0]) / 1e9, 2)
    r.update({f"has_{k}": v for k, v in ev.causes.items()})
    r.update({f"dist_{k}_m": None if v is None else round(v, 1) for k, v in ev.dist.items()})
    rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(out / f"eventi_{args.source}.csv", index=False)
print(f"\n{len(events)} braking events ({args.source})\n")
if len(df):
    show = df.assign(cause_main=df.cause_main.map(B.CAUSE_EN)).rename(columns={
        f"dist_{k}_m": f"dist_{v.replace(' ', '_')}_m" for k, v in B.CAUSE_EN.items()})
    print(show[["scene", "t_start_s", "duration_s", "v_start", "v_min", "peak_decel", "brake_max_bar", "used_pedal",
                "cause_main", "confidence", "dist_pedestrian_m", "dist_vehicle_m", "dist_obstacle_m",
                "dist_crosswalk_m", "dist_stop_line_m", "stop_type", "curve_deg", "vehicle_merging"]]
          .round(2).to_string(index=False))
    print("\nMain causes:", df.cause_main.map(B.CAUSE_EN).value_counts().to_dict())

# ================================================================== writing to Mosaico
if args.source == "mosaico" and not args.no_write:
    from mosaicolabs import Header, Message, SessionLevelErrorPolicy, Time, TopicLevelErrorPolicy
    client = src.client
    for s in sorted({e.scene for e in events}):
        seq = f"nuscenes_mini_{s}__brake_events"
        if client.sequence_handler(seq) is not None:
            if not args.replace:
                print(f"{seq} already exists, skipping (use --replace)")
                continue
            client.sequence_delete(seq)
        meta = dict(client.sequence_handler(f"nuscenes_mini_{s}").user_metadata)
        meta.update({"derived": True, "product": "brake_events", "source_sequence": f"nuscenes_mini_{s}",
                     "script": "scripts/2_braking/find_braking_events.py"})
        nz = lambda v: None if v is None else float(v)
        with client.sequence_create(sequence_name=seq, metadata=meta, on_error=SessionLevelErrorPolicy.Delete) as sw:
            tw = sw.topic_create(topic_name="events/brake", metadata={**vars(P), "note": "candidate cause, heuristic"},
                                 ontology_type=BrakeEvent, on_error=TopicLevelErrorPolicy.Raise)
            for ev in [e for e in events if e.scene == s]:
                tw.push(message=Message(timestamp_ns=ev.start_ns, data=BrakeEvent(
                    header=Header(timestamp=Time.from_nanoseconds(ev.start_ns), frame_id="ego"),
                    duration_s=ev.duration_s, end_offset_ns=ev.end_ns - ev.start_ns, peak_decel=ev.peak_decel,
                    v_start=ev.v_start, v_min=ev.v_min, stopped=ev.stopped, brake_max_bar=ev.brake_max_bar,
                    used_pedal=ev.used_pedal, cause_main=ev.cause_main, confidence=ev.confidence,
                    has_pedestrian=ev.causes["pedone"], has_vehicle=ev.causes["veicolo"],
                    has_obstacle=ev.causes["ostacolo"], vehicle_merging=ev.vehicle_merging, has_curve=ev.causes["curva"], curve_deg=ev.curve_deg,
                    has_crosswalk=ev.causes["strisce"], has_stop_line=ev.causes["stop"], stop_line_type=ev.stop_type,
                    dist_pedestrian_m=nz(ev.dist["pedone"]), dist_vehicle_m=nz(ev.dist["veicolo"]),
                    closing_speed_mps=nz(ev.closing_speed), dist_crosswalk_m=nz(ev.dist["strisce"]),
                    dist_stop_line_m=nz(ev.dist["stop"]), dist_obstacle_m=nz(ev.dist["ostacolo"]))))
        print(f"written {seq}/events/brake")

# ================================================================== images
if args.no_plots or not events:
    raise SystemExit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

COL = {"pedone": "#d62728", "veicolo": "#ff7f0e", "ostacolo": "#8c564b", "strisce": "#1f77b4", "stop": "#9467bd",
       "curva": "#17becf", "nessuna": "#7f7f7f"}
fig, ax = plt.subplots(figsize=(6, 3))
vc = df.cause_main.value_counts().reindex(B.CAUSES, fill_value=0)
ax.bar([B.CAUSE_EN[c] for c in vc.index], vc.values, color=[COL[c] for c in vc.index])
ax.set_title(f"Candidate cause of the {len(df)} braking events (heuristic)", fontsize=10)
fig.tight_layout()
fig.savefig(out / "cause.png", dpi=110)
plt.close(fig)

for ev in events:
    st_ts, st, ego, kfs, m = ctx[id(ev)]
    jpg, t_cam = src.frame(ev.scene, ev.start_ns)
    t2 = ev.start_ns + int(min(max(ev.duration_s, 1.0), 2.5) * 1e9)
    jpg2, t_cam2 = src.frame(ev.scene, t2)
    fig, axs = plt.subplots(1, 4, figsize=(24, 5.5), gridspec_kw={"width_ratios": [1.6, 1.6, 1, 1.2]})
    title = (f"{ev.scene} · braking at {(ev.start_ns - st_ts[0]) / 1e9:.1f} s · candidate cause: {B.CAUSE_EN[ev.cause_main].upper()}"
             f" (conf. {ev.confidence:.2f}) · {ev.v_start * 3.6:.0f}->{ev.v_min * 3.6:.0f} km/h, "
             f"peak {ev.peak_decel:.1f} m/s², brake {ev.brake_max_bar:.0f} bar")
    # 1. frame
    if jpg is not None:
        axs[0].imshow(Image.open(io.BytesIO(jpg)))
        axs[0].set_title(f"CAM_FRONT ({(t_cam - ev.start_ns) / 1e6:+.0f} ms from the start of braking)", fontsize=9)
    else:
        axs[0].text(0.5, 0.5, "frame not available", ha="center")
    axs[0].axis("off")
    if jpg2 is not None:
        axs[1].imshow(Image.open(io.BytesIO(jpg2)))
        axs[1].set_title(f"CAM_FRONT {(t_cam2 - ev.start_ns) / 1e9:+.1f} s later", fontsize=9)
    axs[1].axis("off")
    # 2. top view at the start of braking
    x, y, yaw = ego.at(ev.start_ns)
    a = axs[2]
    for layer, fc in (("walkway", "#e5e5e5"), ("ped_crossing", "#9ecae1"), ("stop_line", "#fc9272")):
        for rec in m.near(layer, x, y, 45):
            for part in getattr(rec.geom, "geoms", [rec.geom]):
                a.fill(*part.exterior.xy, fc=fc, ec="none")
    path = B.future_path(ego, ev.start_ns, P.veh_dist + B.FRONT_OFFSET_M)
    a.plot(*path.xy, color="#ff7f0e", ls="--", lw=1)
    a.fill(*path.buffer(P.veh_half_width).exterior.xy, fc="none", ec="#ff7f0e", ls=":", lw=0.8)
    car = corridor_polygon((x, y), yaw, 4.1, 0.9, -0.8)
    a.fill(*car.exterior.xy, fc="black")
    for o in B.objects_at(kfs, ev.start_ns).values():
        if o["category"].startswith("human"):
            c = "red"
        elif o["category"].startswith("movable_object"):
            c = "#8c564b"
        elif o["category"].startswith("vehicle"):
            c = "#bbbbbb" if ("parked" in o.get("attribute", "") or "without_rider" in o.get("attribute", "")) else "#ff7f0e"
        else:
            continue
        a.plot(o["x"], o["y"], "o", ms=4 if c in ("red", "#8c564b") else 6, color=c, alpha=0.8)
    # vehicle trajectories in the next 6 s (to see who cuts us off)
    for tok, o in B.objects_at(kfs, ev.start_ns).items():
        if o["category"].startswith("vehicle") and "parked" not in o.get("attribute", ""):
            tr = [(k.objs[tok]["x"], k.objs[tok]["y"]) for k in kfs
                  if ev.start_ns <= k.ts <= ev.start_ns + P.merge_horizon_s * 1e9 and tok in k.objs]
            if len(tr) > 1:
                a.plot(*zip(*tr), color="#ff7f0e", lw=0.8, alpha=0.7)
    a.set_xlim(x - 45, x + 45); a.set_ylim(y - 45, y + 45); a.set_aspect("equal")
    a.set_title("top view: pedestrians red, vehicles orange (grey = parked), cones brown,\ncrosswalks blue, stop lines pink, future path dashed, trails = vehicles in the next 6 s", fontsize=9)
    a.set_xticks([]); a.set_yticks([])
    # 3. signals
    a = axs[3]
    w = (st_ts >= ev.start_ns - 4e9) & (st_ts <= ev.end_ns + 3e9)
    tt = (st_ts[w] - ev.start_ns) / 1e9
    a.plot(tt, st["speed_mps"][w] * 3.6, label="speed (km/h)")
    a.plot(tt, st["brake_bar"][w], label="brake (bar)")
    a.plot(tt, st["accel_x"][w] * 5, label="accel. x 5 (m/s²)")
    a.axvspan(0, (ev.end_ns - ev.start_ns) / 1e9, color="#ffd8d8", alpha=0.6)
    a.axhline(0, color="gray", lw=0.5)
    a.set_xlabel("s from the start of braking")
    a.legend(fontsize=8)
    a.set_title("vehicle_state 100 Hz", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    f = out / f"{ev.scene}_{(ev.start_ns - st_ts[0]) / 1e9:04.1f}s.png"
    fig.savefig(f, dpi=80)
    plt.close(fig)
print(f"\nimages in {out}/")
