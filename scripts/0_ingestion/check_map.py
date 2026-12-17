"""Controllo della mappa vettoriale (punto 0): per ogni scena conta strisce, linee di stop e
semafori incontrati lungo il percorso, e i pedoni annotati che stanno sulle strisce.

Non usa Mosaico: serve a verificare che map expansion e annotazioni 3D si "parlino"
(stesso frame di coordinate) prima di costruirci sopra i punti 2 e 3.
Produce out/mappa_scene.csv e out/mappa_<scena>.png (vista dall'alto).

  python scripts/0_ingestion/check_map.py --root ~/data/nuscenes
  python scripts/0_ingestion/check_map.py --root ~/data/nuscenes --plot-scene scene-0553
"""
import argparse
from pathlib import Path

import pandas as pd

from mosaico_nuscenes.nusc_io import LIDAR, NuScenesMini
from mosaico_nuscenes.nusc_map import NuScenesMap, yaw_from_quat_wxyz

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", default="out")
ap.add_argument("--plot-scene", default="scene-0553")
ap.add_argument("--ahead", type=float, default=40, help="lunghezza del corridoio davanti (m)")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(exist_ok=True)

ds = NuScenesMini(args.root)
maps: dict[str, NuScenesMap] = {}
rows = []
for scene in ds.scene_names():
    meta = ds.scene_metadata(scene)
    loc = meta["location"]
    if loc not in maps:
        maps[loc] = NuScenesMap(args.root, loc)
    m = maps[loc]
    poses = [ds.ego_pose_of(r) for r in ds.sensor_records(scene)[LIDAR]]
    seen = {"ped_crossing": set(), "stop_line": set(), "traffic_light": set()}
    for e in poses[::4]:                                   # ~5 Hz basta per il conteggio
        xy, yaw = e["translation"][:2], yaw_from_quat_wxyz(e["rotation"])
        for layer in ("ped_crossing", "stop_line"):
            seen[layer] |= {r.token for r, _ in m.ahead(layer, xy, yaw, args.ahead, 4)}
        seen["traffic_light"] |= {r.token for r in m.near("traffic_light", *xy, 30)}
    peds_on = set()
    for kf in ds.objects_per_keyframe(scene):
        for o in kf["objects"]:
            if o["category"].startswith("human.pedestrian") and m.contains("ped_crossing", o["x"], o["y"], 0.5):
                peds_on.add(o["instance_token"])
    rows.append({"scene": scene, "location": loc, "is_night": meta["is_night"], "is_rain": meta["is_rain"],
                 "strisce_davanti": len(seen["ped_crossing"]), "stop_line_davanti": len(seen["stop_line"]),
                 "semafori_30m": len(seen["traffic_light"]), "pedoni_su_strisce": len(peds_on)})

df = pd.DataFrame(rows)
print(df.to_string(index=False))
df.to_csv(out / "mappa_scene.csv", index=False)

# ---------------------------------------------------------------- vista dall'alto
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("matplotlib non installato: salto il grafico")

scene = args.plot_scene
m = maps[ds.scene_metadata(scene)["location"]]
poses = [ds.ego_pose_of(r) for r in ds.sensor_records(scene)[LIDAR]]
xs = [p["translation"][0] for p in poses]
ys = [p["translation"][1] for p in poses]
cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
r = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 + 40
fig, ax = plt.subplots(figsize=(8, 8))
styles = {"walkway": ("#dddddd", None), "carpark_area": ("#f2e6c9", None),
          "ped_crossing": ("#9ecae1", "#3182bd"), "stop_line": ("#fc9272", "#de2d26")}
for layer, (fc, ec) in styles.items():
    for rec in m.near(layer, cx, cy, r):
        g = rec.geom
        for part in getattr(g, "geoms", [g]):
            ax.fill(*part.exterior.xy, fc=fc, ec=ec or fc, lw=0.6, alpha=0.9)
for rec in m.near("traffic_light", cx, cy, r):
    ax.plot(*rec.geom.xy, color="green", lw=3)
ax.plot(xs, ys, color="black", lw=2, label="percorso ego")
ax.plot(xs[0], ys[0], "k^", ms=9, label="ego inizio")
ax.plot(xs[-1], ys[-1], "ks", ms=7, label="ego fine")
for kf in ds.objects_per_keyframe(scene):
    for o in kf["objects"]:
        if o["category"].startswith("human.pedestrian"):
            on = bool(m.contains("ped_crossing", o["x"], o["y"], 0.5))
            ax.plot(o["x"], o["y"], ".", ms=4, color="red" if on else "#777777")
ax.set_xlim(cx - r, cx + r)
ax.set_ylim(cy - r, cy + r)
ax.set_aspect("equal")
ax.set_title(f"{scene}: strisce (blu), stop line (rosso), semafori (verde), pedoni (rosso = sulle strisce)", fontsize=9)
ax.legend(loc="upper right")
f = out / f"mappa_{scene}.png"
fig.savefig(f, dpi=110, bbox_inches="tight")
print(f"salvato {f}")
