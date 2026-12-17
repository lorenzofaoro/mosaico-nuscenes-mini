"""Prova visiva delle query sui metadati: per ogni query (notte, pioggia, Boston, dopo le 17)
il server restituisce le sequence; da ognuna prendiamo DAL SERVER un frame CAM_FRONT e i dati del
veicolo nello stesso istante (campione più vicino di ogni CAN), e li mettiamo in un'immagine.

Non serve il punto 1: legge i topic grezzi caricati da scripts/0_ingestion/ingest.py.
Produce out/prove/<query>.png e stampa una tabella con lo scarto temporale di ogni campione dal frame.

  python scripts/0_ingestion/visual_checks.py                 # frame a metà scena
  python scripts/0_ingestion/visual_checks.py --at 5.0        # frame a 5 s dall'inizio di ogni scena
"""
import argparse
import io
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from mosaicolabs import IMU, CompressedImage, MosaicoClient, MotionState, Query, QuerySequence

from mosaico_nuscenes.ontology_nuscenes import PedalSensors, SteerAngle, VehicleMonitor

ap = argparse.ArgumentParser()
ap.add_argument("--at", type=float, help="secondi dall'inizio scena (default: metà scena)")
ap.add_argument("--out", default="out/prove")
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=6726)
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
MS = 1_000_000
BASE = "nuscenes_mini_scene-####"         # solo le sequence originali, non le derivate (__...)

QUERIES = {
    "notte": QuerySequence().with_name_match(BASE).with_user_metadata("is_night", eq=True),
    "pioggia": QuerySequence().with_name_match(BASE).with_user_metadata("is_rain", eq=True),
    "boston": QuerySequence().with_name_match(BASE).with_user_metadata("city", eq="boston"),
    "dopo_le_17": QuerySequence().with_name_match(BASE).with_user_metadata("hour_local", gt=17),
}


def topic(sh, name):
    return sh.get_topic_handler(next(t for t in sh.topics if t.lstrip("/") == name))


def nearest(sh, name, t, half_window_ms=100):
    """Campione del topic più vicino all'istante t, letto dal server in una finestra stretta."""
    best = None
    for msg in topic(sh, name).get_data_streamer(start_timestamp_ns=t - half_window_ms * MS,
                                                 end_timestamp_ns=t + half_window_ms * MS):
        if best is None or abs(msg.timestamp_ns - t) < abs(best.timestamp_ns - t):
            best = msg
    return best


def last_before(sh, name, t, window_ms=1500):
    """Ultimo campione <= t (quello che vedrebbe una politica Hold)."""
    last = None
    for msg in topic(sh, name).get_data_streamer(start_timestamp_ns=t - window_ms * MS, end_timestamp_ns=t + 1):
        if msg.timestamp_ns <= t:
            last = msg
    return last


with MosaicoClient.connect(args.host, args.port) as client:
    for qname, q in QUERIES.items():
        resp = client.query(query=Query(q))
        seqs = sorted(item.sequence.name for item in resp) if resp else []
        print(f"\n=== {qname}: {len(seqs)} sequence")
        if not seqs:
            continue
        fig, axs = plt.subplots(1, len(seqs), figsize=(6 * len(seqs), 6.2), squeeze=False)
        for ax, seq in zip(axs[0], seqs):
            sh = client.sequence_handler(seq)
            meta = sh.user_metadata
            t0, t1 = sh.timestamp_ns_min, sh.timestamp_ns_max
            target = t0 + int(args.at * 1e9) if args.at is not None else (t0 + t1) // 2
            # 1. il frame: primo CAM_FRONT dopo l'istante scelto
            cam = None
            for msg in topic(sh, "cam/CAM_FRONT").get_data_streamer(start_timestamp_ns=target,
                                                                    end_timestamp_ns=target + 200 * MS):
                cam = msg
                break
            t = cam.timestamp_ns
            img = Image.open(io.BytesIO(cam.get_data(CompressedImage).data))
            # 2. i dati del veicolo allo stesso istante
            pose = nearest(sh, "can/pose", t)
            ped = nearest(sh, "can/pedals", t, 20)
            st = nearest(sh, "can/steer", t)
            imu = nearest(sh, "can/imu", t)
            vm = last_before(sh, "can/vehicle_monitor", t)
            ms = pose.get_data(MotionState)
            rows = [
                ("velocità (pose 50 Hz)", f"{ms.velocity.linear.x * 3.6:5.1f} km/h", pose),
                ("accelerazione long.", f"{ms.acceleration.linear.x:+5.2f} m/s²", pose),
                ("pedale freno (1 kHz)", f"{ped.get_data(PedalSensors).brake_sensor:5.3f} grezzo", ped),
                ("acceleratore (1 kHz)", f"{ped.get_data(PedalSensors).throttle_sensor:5.3f} grezzo", ped),
                ("sterzo (100 Hz)", f"{st.get_data(SteerAngle).value:+5.2f} rad", st),
                ("imbardata (IMU 100 Hz)", f"{imu.get_data(IMU).angular_velocity.z:+5.2f} rad/s", imu),
                ("vehicle_monitor 2 Hz", f"{vm.get_data(VehicleMonitor).vehicle_speed:5.1f} km/h, "
                                         f"freno {vm.get_data(VehicleMonitor).brake:.0f} bar", vm),
            ]
            scene = seq.replace("nuscenes_mini_", "")
            print(f"{scene}  frame a {(t - t0) / 1e9:5.2f} s  ({meta.get('location')}, ore {meta.get('hour_local')})")
            for label, val, msg in rows:
                print(f"    {label:24s} {val:28s} scarto {(msg.timestamp_ns - t) / 1e6:+7.1f} ms")
            ax.imshow(img)
            ax.axis("off")
            desc = "\n".join(textwrap.wrap(meta.get("description", ""), 60))
            ax.set_title(f"{scene} · {meta.get('location')} · ore {meta.get('hour_local')}\n{desc}", fontsize=9)
            txt = f"frame CAM_FRONT a {(t - t0) / 1e9:.2f} s\n" + "\n".join(
                f"{label}: {val}  ({(msg.timestamp_ns - t) / 1e6:+.0f} ms)" for label, val, msg in rows)
            ax.text(0.0, -0.02, txt, transform=ax.transAxes, va="top", fontsize=8, family="monospace")
        fig.suptitle(f"Query lato server: {qname}  ({len(seqs)} sequence)", fontsize=12)
        fig.tight_layout()
        f = out / f"{qname}.png"
        fig.savefig(f, dpi=90, bbox_inches="tight")
        plt.close(fig)
        print(f"salvato {f}")
