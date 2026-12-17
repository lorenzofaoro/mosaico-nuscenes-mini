"""Visual check of the metadata queries: for each query (night, rain, Boston, after 17:00)
the server returns the sequences; from each one we take FROM THE SERVER a CAM_FRONT frame and the
vehicle data at the same instant (closest sample of each CAN message), and put them in one image.

Point 1 is not needed: it reads the raw topics loaded by scripts/0_ingestion/ingest.py.
Produces out/prove/<query>.png and prints a table with the time offset of each sample from the frame.

  python scripts/0_ingestion/visual_checks.py                 # frame at mid-scene
  python scripts/0_ingestion/visual_checks.py --at 5.0        # frame 5 s after the start of each scene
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
ap.add_argument("--at", type=float, help="seconds from the start of the scene (default: mid-scene)")
ap.add_argument("--out", default="out/prove")
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=6726)
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
MS = 1_000_000
BASE = "nuscenes_mini_scene-####"         # original sequences only, not the derived ones (__...)

QUERIES = {
    "night": QuerySequence().with_name_match(BASE).with_user_metadata("is_night", eq=True),
    "rain": QuerySequence().with_name_match(BASE).with_user_metadata("is_rain", eq=True),
    "boston": QuerySequence().with_name_match(BASE).with_user_metadata("city", eq="boston"),
    "after_17": QuerySequence().with_name_match(BASE).with_user_metadata("hour_local", gt=17),
}


def topic(sh, name):
    return sh.get_topic_handler(next(t for t in sh.topics if t.lstrip("/") == name))


def nearest(sh, name, t, half_window_ms=100):
    """Sample of the topic closest to instant t, read from the server in a narrow window."""
    best = None
    for msg in topic(sh, name).get_data_streamer(start_timestamp_ns=t - half_window_ms * MS,
                                                 end_timestamp_ns=t + half_window_ms * MS):
        if best is None or abs(msg.timestamp_ns - t) < abs(best.timestamp_ns - t):
            best = msg
    return best


def last_before(sh, name, t, window_ms=1500):
    """Last sample <= t (the one a Hold policy would see)."""
    last = None
    for msg in topic(sh, name).get_data_streamer(start_timestamp_ns=t - window_ms * MS, end_timestamp_ns=t + 1):
        if msg.timestamp_ns <= t:
            last = msg
    return last


with MosaicoClient.connect(args.host, args.port) as client:
    for qname, q in QUERIES.items():
        resp = client.query(query=Query(q))
        seqs = sorted(item.sequence.name for item in resp) if resp else []
        print(f"\n=== {qname}: {len(seqs)} sequences")
        if not seqs:
            continue
        fig, axs = plt.subplots(1, len(seqs), figsize=(6 * len(seqs), 6.2), squeeze=False)
        for ax, seq in zip(axs[0], seqs):
            sh = client.sequence_handler(seq)
            meta = sh.user_metadata
            t0, t1 = sh.timestamp_ns_min, sh.timestamp_ns_max
            target = t0 + int(args.at * 1e9) if args.at is not None else (t0 + t1) // 2
            # 1. the frame: first CAM_FRONT after the chosen instant
            cam = None
            for msg in topic(sh, "cam/CAM_FRONT").get_data_streamer(start_timestamp_ns=target,
                                                                    end_timestamp_ns=target + 200 * MS):
                cam = msg
                break
            t = cam.timestamp_ns
            img = Image.open(io.BytesIO(cam.get_data(CompressedImage).data))
            # 2. the vehicle data at the same instant
            pose = nearest(sh, "can/pose", t)
            ped = nearest(sh, "can/pedals", t, 20)
            st = nearest(sh, "can/steer", t)
            imu = nearest(sh, "can/imu", t)
            vm = last_before(sh, "can/vehicle_monitor", t)
            ms = pose.get_data(MotionState)
            rows = [
                ("speed (pose 50 Hz)", f"{ms.velocity.linear.x * 3.6:5.1f} km/h", pose),
                ("longitudinal accel.", f"{ms.acceleration.linear.x:+5.2f} m/s²", pose),
                ("brake pedal (1 kHz)", f"{ped.get_data(PedalSensors).brake_sensor:5.3f} raw", ped),
                ("throttle (1 kHz)", f"{ped.get_data(PedalSensors).throttle_sensor:5.3f} raw", ped),
                ("steering (100 Hz)", f"{st.get_data(SteerAngle).value:+5.2f} rad", st),
                ("yaw rate (IMU 100 Hz)", f"{imu.get_data(IMU).angular_velocity.z:+5.2f} rad/s", imu),
                ("vehicle_monitor 2 Hz", f"{vm.get_data(VehicleMonitor).vehicle_speed:5.1f} km/h, "
                                         f"brake {vm.get_data(VehicleMonitor).brake:.0f} bar", vm),
            ]
            scene = seq.replace("nuscenes_mini_", "")
            print(f"{scene}  frame at {(t - t0) / 1e9:5.2f} s  ({meta.get('location')}, hour {meta.get('hour_local')})")
            for label, val, msg in rows:
                print(f"    {label:24s} {val:28s} offset {(msg.timestamp_ns - t) / 1e6:+7.1f} ms")
            ax.imshow(img)
            ax.axis("off")
            desc = "\n".join(textwrap.wrap(meta.get("description", ""), 60))
            ax.set_title(f"{scene} · {meta.get('location')} · hour {meta.get('hour_local')}\n{desc}", fontsize=9)
            txt = f"CAM_FRONT frame at {(t - t0) / 1e9:.2f} s\n" + "\n".join(
                f"{label}: {val}  ({(msg.timestamp_ns - t) / 1e6:+.0f} ms)" for label, val, msg in rows)
            ax.text(0.0, -0.02, txt, transform=ax.transAxes, va="top", fontsize=8, family="monospace")
        fig.suptitle(f"Server-side query: {qname}  ({len(seqs)} sequences)", fontsize=12)
        fig.tight_layout()
        f = out / f"{qname}.png"
        fig.savefig(f, dpi=90, bbox_inches="tight")
        plt.close(fig)
        print(f"saved {f}")
