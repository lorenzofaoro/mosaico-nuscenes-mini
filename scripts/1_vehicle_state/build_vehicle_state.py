"""Punto 1: costruisce vehicle_state (VehicleMonitorV2) e lo salva in Mosaico come topic.

Frequenza e politica sono parametri. La calibrazione (raggio ruota, freno, acceleratore) si fa
per veicolo su tutte le sue scene: Boston (n008) e Singapore (n015) sono due auto diverse.

Dove finisce il topic: in una sequence derivata nuscenes_mini_<scena>__vehicle_state, con gli
stessi metadati della sequence originale (is_night, city, ...) più parametri e calibrazione.
Motivo: l'SDK 0.9.0 non ha un comando per cancellare un singolo topic, quindi per poter rifare il
calcolo con altri parametri teniamo i derivati in una sequence che si può cancellare e ricreare
(--replace) senza toccare i dati grezzi.

  python scripts/1_vehicle_state/build_vehicle_state.py --root ~/data/nuscenes                          # 100 Hz, linear, scrive
  python scripts/1_vehicle_state/build_vehicle_state.py --root ~/data/nuscenes --hz 50 --policy hold --replace
  python scripts/1_vehicle_state/build_vehicle_state.py --root ~/data/nuscenes --source offline --no-write   # solo parquet
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from mosaico_nuscenes.nusc_io import NuScenesMini
from mosaico_nuscenes.ontology_nuscenes import VehicleMonitorV2      # prima di qualunque lettura dal server
from mosaico_nuscenes import vehicle_state_lib as L

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--scenes", nargs="*")
ap.add_argument("--source", choices=["mosaico", "offline"], default="mosaico")
ap.add_argument("--hz", type=float, default=100)
ap.add_argument("--policy", choices=["linear", "hold", "asof", "nearest"], default="linear")
ap.add_argument("--slip-thr", type=float, default=0.10)
ap.add_argument("--spread-thr", type=float, default=0.15)
ap.add_argument("--slip-min-ms", type=float, default=100)
ap.add_argument("--slip-min-speed", type=float, default=3.0, help="m/s: sotto, niente flag di slittamento")
ap.add_argument("--no-write", action="store_true", help="non scrivere in Mosaico, solo parquet")
ap.add_argument("--replace", action="store_true", help="ricrea la sequence derivata se esiste")
ap.add_argument("--out", default="out/vehicle_state")
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=6726)
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

ds = NuScenesMini(args.root)
all_scenes = ds.scene_names()
scenes = args.scenes or all_scenes
vehicle_of = {s: ds.scene_metadata(s)["vehicle"] for s in all_scenes}

client = None
if args.source == "mosaico" or not args.no_write:
    from mosaicolabs import MosaicoClient
    client = MosaicoClient.connect(args.host, args.port)

# 1. sorgenti di tutte le scene (servono tutte per calibrare per veicolo)
t0 = time.time()
sig = {}
for s in all_scenes:
    sig[s] = L.load_mosaico(client, f"nuscenes_mini_{s}") if args.source == "mosaico" else L.load_offline(ds, s)
print(f"sorgenti lette da {args.source} in {time.time() - t0:.1f}s")

# 2. calibrazione per veicolo
cal = L.calibrate(sig, vehicle_of)
for veh, c in cal.items():
    print(f"calibrazione {veh}: raggio ruota {c['wheel_radius_m']:.3f} m, "
          f"freno bar = {c['brake_gain']:.1f} x raw {c['brake_offset']:+.1f} (R2 {c['brake_r2']:.2f}, "
          f"{c['brake_hold_points']} punti di mantenimento automatico esclusi), "
          f"acceleratore R2 {c['throttle_r2']:.2f}")
(out / "calibrazione.json").write_text(json.dumps(cal, indent=2))

# 3. vehicle_state per scena
params = {"hz": args.hz, "policy": args.policy, "slip_thr": args.slip_thr,
          "spread_thr": args.spread_thr, "slip_min_ms": args.slip_min_ms, "slip_min_speed": args.slip_min_speed}
tag = f"{args.policy}_{args.hz:g}hz"
for s in scenes:
    df = L.build_state(sig[s], cal[vehicle_of[s]], hz=args.hz, policy=args.policy,
                       slip_thr=args.slip_thr, spread_thr=args.spread_thr, slip_min_ms=args.slip_min_ms,
                       slip_min_speed=args.slip_min_speed)
    f = out / f"{s}_{tag}_{args.source}.parquet"
    df.to_parquet(f)
    print(f"{s}: {len(df)} righe a {args.hz:g} Hz, v max {df.speed_mps.max():4.1f} m/s, "
          f"freno max {df.brake_bar.max():4.1f} bar, slip {int(df.slip.sum())} campioni, "
          f"auto hold {100 * df.brake_hold.mean():3.0f}%  -> {f}")
    if args.no_write:
        continue

    from mosaicolabs import Header, Message, SessionLevelErrorPolicy, Time, TopicLevelErrorPolicy
    base = client.sequence_handler(f"nuscenes_mini_{s}")
    seq = f"nuscenes_mini_{s}__vehicle_state"
    if client.sequence_handler(seq) is not None:
        if not args.replace:
            print(f"  {seq} esiste già, salto (usa --replace)")
            continue
        client.sequence_delete(seq)
    meta = dict(base.user_metadata) if base is not None else ds.scene_metadata(s)
    meta.update({"derived": True, "source_sequence": f"nuscenes_mini_{s}", "product": "vehicle_state",
                 "script": "scripts/1_vehicle_state/build_vehicle_state.py"})
    clean = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in cal[vehicle_of[s]].items()}
    topic_meta = {**params, "calibration": clean, "unit_speed": "m/s",
                  "sources": "can_pose can_imu can_steer can_wheels can_pedals can_vehicle_monitor"}
    fields = [c for c in df.columns if c != "timestamp_ns"]
    with client.sequence_create(sequence_name=seq, metadata=meta,
                                on_error=SessionLevelErrorPolicy.Delete) as sw:
        tw = sw.topic_create(topic_name="vehicle_state", metadata=topic_meta,
                             ontology_type=VehicleMonitorV2, on_error=TopicLevelErrorPolicy.Raise)
        for row in df.itertuples(index=False):
            ts = int(row.timestamp_ns)
            vals = {k: (bool(getattr(row, k)) if df[k].dtype == bool else float(getattr(row, k))) for k in fields}
            tw.push(message=Message(timestamp_ns=ts, data=VehicleMonitorV2(
                header=Header(timestamp=Time.from_nanoseconds(ts), frame_id="ego"), **vals)))
    print(f"  scritto {seq}/vehicle_state ({len(df)} msg)")

if client is not None:
    client.close()
