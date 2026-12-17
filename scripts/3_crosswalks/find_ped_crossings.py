"""Punto 3: pedoni sulle strisce davanti all'auto e reazione del conducente.

Per ogni keyframe (2 Hz) prendiamo le strisce (layer ped_crossing della mappa) che stanno sul
percorso davanti all'auto entro --ahead metri, e controlliamo quali pedoni annotati (posizione 3D,
non il riquadro in camera) cadono dentro il poligono (margine --margin m). Il primo keyframe in cui
un pedone è sulle strisce è l'evento. Poi da vehicle_state misuriamo:
  reazione   inizio frenata (accel_x < --decel o freno > --brake bar) meno istante di ingresso;
             negativa = stava già frenando prima (anticipo), vuota = non ha frenato
  quanto     velocità all'ingresso, minima, differenza, decelerazione di picco
  dove       se si ferma, distanza dal paraurti al bordo delle strisce
Confronto: passaggi sulle stesse strisce SENZA pedoni (velocità minima nel passaggio).

Scrive events/ped_crossing in nuscenes_mini_<scena>__ped_crossing_events, out/strisce/eventi_*.csv,
out/strisce/reazione.png.

  python scripts/3_crosswalks/find_ped_crossings.py --root ~/data/nuscenes
  python scripts/3_crosswalks/find_ped_crossings.py --root ~/data/nuscenes --source offline --no-write
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Point

from mosaico_nuscenes.nusc_io import NuScenesMini
from mosaico_nuscenes.ontology_nuscenes import PedCrossingEvent
from mosaico_nuscenes.nusc_map import NuScenesMap, _coords
from mosaico_nuscenes import brake_lib as B
from mosaico_nuscenes.sources import OfflineSource, ServerSource, write_derived

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--source", choices=["mosaico", "offline"], default="mosaico")
ap.add_argument("--ahead", type=float, default=40.0)
ap.add_argument("--margin", type=float, default=0.5)
ap.add_argument("--decel", type=float, default=-0.5)
ap.add_argument("--brake", type=float, default=1.0)
ap.add_argument("--horizon", type=float, default=8.0, help="s dopo l'ingresso in cui cercare la reazione")
ap.add_argument("--no-write", action="store_true")
ap.add_argument("--replace", action="store_true")
ap.add_argument("--out", default="out/strisce")
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=6726)
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
FRONT = B.FRONT_OFFSET_M

ds = NuScenesMini(args.root)
src = ServerSource(args.host, args.port) if args.source == "mosaico" else OfflineSource(ds)
maps = {}


def crossings_ahead(m, ego, t):
    """[(record, distanza dal paraurti al bordo vicino lungo il percorso, path)] per le strisce davanti."""
    x, y, _ = ego.at(t)
    path = B.future_path(ego, t, args.ahead + FRONT + 10)
    corr = path.buffer(2.0)
    res = []
    for rec in m.near("ped_crossing", x, y, args.ahead + FRONT + 10):
        if rec.geom.intersects(corr):
            d = min(path.project(Point(c)) for c in _coords(rec.geom.intersection(corr))) - FRONT
            if -2.0 <= d <= args.ahead:
                res.append((rec, d, path))
    return res


events, controls = [], []
for scene in ds.scene_names():
    meta = ds.scene_metadata(scene)
    m = maps.setdefault(meta["location"], NuScenesMap(args.root, meta["location"]))
    st_ts, st = src.state(scene)
    ego, kfs = src.ego(scene), src.keyframes(scene)
    v_at = lambda t: float(np.interp(t, st_ts, st["speed_mps"]))
    seen_cross, first = {}, {}
    for k in kfs:
        if k.ts < st_ts[0] or k.ts > st_ts[-1]:
            continue
        for rec, d, path in crossings_ahead(m, ego, k.ts):
            seen_cross.setdefault(rec.token, []).append((k.ts, d))
            for tok, o in k.objs.items():
                if o["category"].startswith("human.pedestrian") and rec.geom.distance(Point(o["x"], o["y"])) <= args.margin:
                    if (rec.token, tok) not in first and d > 0:      # strisce ancora davanti all'auto
                        first[(rec.token, tok)] = (k.ts, d, "moving" in o.get("attribute", ""), rec, path)
    # reazione per ogni (strisce, pedone)
    for (ctok, ptok), (te, d, moving, rec, path) in first.items():
        w = (st_ts >= te - 1e9) & (st_ts <= te + args.horizon * 1e9)
        tw, v, ax, br = st_ts[w], st["speed_mps"][w], st["accel_x"][w], st["brake_bar"][w]
        # l'auto passa le strisce quando il paraurti supera il bordo vicino: fine della finestra
        s0 = path.project(Point(*ego.at(te)[:2]))
        travelled = np.array([path.project(Point(*ego.at(int(t))[:2])) - s0 for t in tw])
        before = travelled <= d + 0.5
        tw, v, ax, br, travelled = tw[before], v[before], ax[before], br[before], travelled[before]
        v_e = round(float(v_at(te)), 3)             # niente residui tipo 1e-259
        already = v_e < 0.3
        brk = ((ax < args.decel) | (br > args.brake)) & (v > 0.3)
        onset = int(tw[np.argmax(brk)]) if brk.any() else None
        if onset is not None and brk[0]:            # stava già frenando a te - 1 s: cerco l'inizio vero
            i = int(np.searchsorted(st_ts, tw[0]))
            all_brk = ((st["accel_x"] < args.decel) | (st["brake_bar"] > args.brake)) & (st["speed_mps"] > 0.3)
            while i > 0 and all_brk[i - 1]:
                i -= 1
            onset = int(st_ts[i])
        v_min = round(float(v.min()), 3) if len(v) else v_e
        stopped = v_min < 0.3
        stop_dist = None
        if stopped and not already:
            j = int(np.argmax(v < 0.3))
            stop_dist = float(d - travelled[j])
        events.append({"scene": scene, "t_s": round((te - st_ts[0]) / 1e9, 2), "ts": te, "ped_token": ptok,
                       "crossing_token": ctok, "ped_moving": moving, "dist_to_crossing_m": round(d, 1),
                       "v_at_entry": v_e, "already_stopped": already, "braked": onset is not None,
                       "reaction_time_s": None if onset is None or already else round((onset - te) / 1e9, 2),
                       "v_min": v_min, "delta_v": v_e - v_min, "peak_decel": float(ax.min()) if len(ax) else 0.0,
                       "stopped": stopped, "stop_dist_m": None if stop_dist is None else round(stop_dist, 1)})
    # controlli: strisce passate senza nessun pedone sopra
    occupied = {c for c, _ in first}
    for ctok, obs in seen_cross.items():
        if ctok in occupied:
            continue
        t_first, d_first = obs[0]
        if d_first < 10:
            continue
        w = (st_ts >= t_first) & (st_ts <= obs[-1][0] + 1e9)
        controls.append({"scene": scene, "crossing_token": ctok, "v_approach": v_at(t_first),
                         "v_min": float(st["speed_mps"][w].min())})

ev = pd.DataFrame(events)
ct = pd.DataFrame(controls)
ev.to_csv(out / f"eventi_{args.source}.csv", index=False)
ct.to_csv(out / f"controlli_{args.source}.csv", index=False)
print(f"\n{len(ev)} pedoni sulle strisce davanti all'auto ({args.source}), "
      f"{ev.crossing_token.nunique() if len(ev) else 0} strisce diverse\n")
if len(ev):
    cols = ["scene", "t_s", "ped_moving", "dist_to_crossing_m", "v_at_entry", "already_stopped", "braked",
            "reaction_time_s", "v_min", "delta_v", "peak_decel", "stopped", "stop_dist_m"]
    print(ev[cols].round(2).to_string(index=False))
    moving = ev[~ev.already_stopped]
    print(f"\nAuto in movimento all'ingresso del pedone: {len(moving)}; ha frenato in {int(moving.braked.sum())}, "
          f"si è fermata in {int(moving.stopped.sum())}")
    if moving.reaction_time_s.notna().any():
        print(f"tempo di reazione mediano {moving.reaction_time_s.median():+.2f} s (negativo = anticipo)")
if len(ct):
    print(f"\nControllo: {len(ct)} passaggi su strisce vuote, velocità minima mediana {ct.v_min.median() * 3.6:.0f} km/h "
          f"(con pedone: {ev[~ev.already_stopped].v_min.median() * 3.6 if len(ev) else float('nan'):.0f} km/h)")

# ---------------------------------------------------------------- scrittura in Mosaico
if args.source == "mosaico" and not args.no_write and len(ev):
    from mosaicolabs import Header, Message, Time
    for scene, g in ev.groupby("scene"):
        nz = lambda x: None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)
        g = g.sort_values("ts").copy()
        # più pedoni nello stesso keyframe: stesso istante. Li separiamo di 1 µs per tenerli tutti
        g["ts_w"] = g.ts + g.groupby("ts").cumcount() * 1000
        msgs = (Message(timestamp_ns=int(r.ts_w), data=PedCrossingEvent(
            header=Header(timestamp=Time.from_nanoseconds(int(r.ts_w)), frame_id="map"),
            ped_token=r.ped_token, crossing_token=r.crossing_token, ped_moving=bool(r.ped_moving),
            dist_to_crossing_m=float(r.dist_to_crossing_m), v_at_entry=float(r.v_at_entry),
            already_stopped=bool(r.already_stopped), braked=bool(r.braked), v_min=float(r.v_min),
            delta_v=float(r.delta_v), peak_decel=float(r.peak_decel), stopped=bool(r.stopped),
            reaction_time_s=nz(r.reaction_time_s), stop_dist_m=nz(r.stop_dist_m)))
            for r in g.itertuples())
        write_derived(src.client, scene, "ped_crossing_events", "events/ped_crossing", PedCrossingEvent, msgs,
                      {k: v for k, v in vars(args).items() if k not in ("root", "host", "port", "out")},
                      args.replace, "scripts/3_crosswalks/find_ped_crossings.py")

# ---------------------------------------------------------------- grafico
if len(ev):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5))
    for r in ev.drop_duplicates(["scene", "crossing_token"]).itertuples():
        st_ts, st = src.state(r.scene)
        w = (st_ts >= r.ts - 3e9) & (st_ts <= r.ts + 6e9)
        ax.plot((st_ts[w] - r.ts) / 1e9, st["speed_mps"][w] * 3.6, lw=1.2,
                label=f"{r.scene} t={r.t_s:.1f}s strisce a {r.dist_to_crossing_m:.0f} m")
    ax.axvline(0, color="k", lw=0.8)
    ax.text(0.05, ax.get_ylim()[1] * 0.95, "pedone sulle strisce", fontsize=8)
    ax.set_xlabel("s dal primo pedone sulle strisce")
    ax.set_ylabel("velocità (km/h)")
    ax.set_title("Reazione del conducente ai pedoni sulle strisce (una curva per strisce)", fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "reazione.png", dpi=110)
    print(f"\nsalvato {out / 'reazione.png'}")
