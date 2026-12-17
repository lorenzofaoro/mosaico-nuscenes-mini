"""Point 1: building vehicle_state (VehicleMonitorV2) from CAN messages at different rates.

Used by scripts/1_vehicle_state/build_vehicle_state.py (writes the topic to Mosaico) and scripts/1_vehicle_state/compare_sync_policies.py
(Hold vs Linear experiment). Sources are read from Mosaico (--source mosaico) or from the
files (--source offline): the two paths must give the same numbers.

Sources (topics created by scripts/0_ingestion/ingest.py):
  can/pose             50 Hz  speed and longitudinal acceleration (main reference)
  can/imu             100 Hz  yaw rate, lateral acceleration
  can/steer           100 Hz  steering angle
  can/wheels          100 Hz  rpm of the 4 wheels
  can/pedals         ~1 kHz   raw brake and throttle (0-1)
  can/vehicle_monitor   2 Hz  brake in bar and throttle: only to calibrate the pedals
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from mosaicolabs.ml import SyncAsOf, SyncHold

# Custom types must be registered BEFORE reading from the server: if the SDK meets an unknown tag
# (e.g. VehicleMonitor) it creates a class with that name on the fly, and a later import of
# ontology_nuscenes fails with "Duplicate ontology registry key".
from . import ontology_nuscenes  # noqa: F401
from .sync_extra import SyncLinear, SyncNearest

# signal name -> (topic, {field in the Mosaico DataFrame: key in the CAN JSON}, nominal rate)
SOURCES = {
    "pose": ("can/pose", {"velocity.linear.x": ("vel", 0), "acceleration.linear.x": ("accel", 0)}, 50),
    "imu": ("can/imu", {"angular_velocity.z": ("rotation_rate", 2), "acceleration.y": ("linear_accel", 1)}, 100),
    "steer": ("can/steer", {"value": ("value", None)}, 100),
    "wheels": ("can/wheels", {"fl_rpm": ("FL_wheel_speed", None), "fr_rpm": ("FR_wheel_speed", None),
                              "rl_rpm": ("RL_wheel_speed", None), "rr_rpm": ("RR_wheel_speed", None)}, 100),
    "pedals": ("can/pedals", {"brake_sensor": ("brake_sensor", None),
                              "throttle_sensor": ("throttle_sensor", None)}, 1000),
    "vm": ("can/vehicle_monitor", {"brake": ("brake", None), "throttle": ("throttle", None),
                                   "vehicle_speed": ("vehicle_speed", None)}, 2),
}
CAN_FILE = {"pose": "pose", "imu": "ms_imu", "steer": "steeranglefeedback", "wheels": "zoe_veh_info",
            "pedals": "zoesensors", "vm": "vehicle_monitor"}
FAST = ["pose", "imu", "steer", "wheels", "pedals"]


@dataclass
class Signal:
    ts: np.ndarray                 # int64 ns, sorted
    val: dict[str, np.ndarray]     # field -> float64


# ------------------------------------------------------------------ reading the sources
def load_offline(ds, scene: str) -> dict[str, Signal]:
    out = {}
    for name, (_, fields, _) in SOURCES.items():
        msgs = ds.can(scene, CAN_FILE[name])
        ts = np.array([m["utime"] for m in msgs], dtype=np.int64) * 1000
        val = {}
        for field, (key, idx) in fields.items():
            col = [m[key] if idx is None else m[key][idx] for m in msgs]
            # float32 as in Mosaico for the custom types, so offline and server match
            dtype = np.float32 if name in ("steer", "wheels", "pedals", "vm") else np.float64
            val[field] = np.asarray(col, dtype=dtype).astype(np.float64)
        out[name] = Signal(ts, val)
    return out


def load_mosaico(client, seq_name: str) -> dict[str, Signal]:
    from mosaicolabs.ml import DataFrameExtractor
    sh = client.sequence_handler(seq_name)
    if sh is None:
        raise SystemExit(f"{seq_name} not found: did you run scripts/0_ingestion/ingest.py?")
    out = {}
    for name, (topic, fields, _) in SOURCES.items():
        server_topic = next(t for t in sh.topics if t.lstrip("/") == topic)
        chunks = DataFrameExtractor(sh).to_pandas_chunks(topics=[server_topic], window_sec=60)
        df = pd.concat(list(chunks), ignore_index=True).sort_values("timestamp_ns", kind="stable")
        val = {}
        for field in fields:
            col = next(c for c in df.columns if c.endswith("." + field))
            val[field] = df[col].to_numpy(np.float64)
        out[name] = Signal(df["timestamp_ns"].to_numpy(np.int64), val)
    return out


# ------------------------------------------------------------------ utilities
def box_average(ts: np.ndarray, v: np.ndarray, window_ns: int) -> np.ndarray:
    """Causal moving average over the time window (t - window, t]: anti-aliasing before decimating."""
    c = np.concatenate([[0.0], np.cumsum(v)])
    left = np.searchsorted(ts, ts - window_ns, side="right")
    right = np.arange(1, len(ts) + 1)
    return (c[right] - c[left]) / (right - left)


def make_policy(name: str, src_hz: float):
    period = int(1e9 / src_hz)
    if name == "hold":
        return SyncHold()
    if name == "asof":
        return SyncAsOf(3 * period)
    if name == "nearest":
        return SyncNearest(3 * period)
    if name == "linear":
        return SyncLinear(max(5 * period, 200_000_000))
    raise ValueError(name)


def align(grid, sig: Signal, field: str, policy: str, src_hz: float) -> np.ndarray:
    res = make_policy(policy, src_hz).apply(grid, sig.ts, sig.val[field])
    return np.array([np.nan if x is None else float(x) for x in res])


def age_ms(grid, ts) -> np.ndarray:
    """Age of the last sample <= t (staleness of the source), in ms."""
    i = np.searchsorted(ts, grid, side="right") - 1
    out = np.full(len(grid), np.nan)
    ok = i >= 0
    out[ok] = (grid[ok] - ts[i[ok]]) / 1e6
    return out


def runs_at_least(mask: np.ndarray, n: int) -> np.ndarray:
    """Keeps only the True runs at least n samples long."""
    out = np.zeros_like(mask)
    i = 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]:
                j += 1
            if j - i >= n:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


# ------------------------------------------------------------------ calibration
def calibrate(per_scene: dict[str, dict[str, Signal]], vehicle_of: dict[str, str]) -> dict[str, dict]:
    """Per vehicle (Boston n008 and Singapore n015 are different cars), over all its scenes:
    - wheel radius r: v_pose = r * w_wheels, with w in rad/s, above 3 m/s and driving almost straight;
    - brake: brake_bar = a * brake_raw + b at the vehicle_monitor samples (2 Hz);
    - throttle: throttle_vm = a * throttle_raw + b, likewise.
    """
    cal = {}
    for veh in sorted(set(vehicle_of.values())):
        scenes = [s for s, v in vehicle_of.items() if v == veh and s in per_scene]
        vs, ws, braw, bbar, traw, tvm, vspd = [], [], [], [], [], [], []
        for s in scenes:
            sig = per_scene[s]
            p, w, ped, vm, imu = sig["pose"], sig["wheels"], sig["pedals"], sig["vm"], sig["imu"]
            wm = np.mean([w.val[k] for k in ("fl_rpm", "fr_rpm", "rl_rpm", "rr_rpm")], axis=0) * 2 * math.pi / 60
            w_at = np.interp(p.ts, w.ts, wm)
            yaw = np.interp(p.ts, imu.ts, imu.val["angular_velocity.z"])
            ok = (p.val["velocity.linear.x"] > 3) & (np.abs(yaw) < 0.05) & (np.abs(p.val["acceleration.linear.x"]) < 0.5)
            vs.append(p.val["velocity.linear.x"][ok]); ws.append(w_at[ok])
            # pedals: average of the last 50 ms before each vehicle_monitor message
            for raw_key, dst_raw in (("brake_sensor", braw), ("throttle_sensor", traw)):
                sm = box_average(ped.ts, ped.val[raw_key], 50_000_000)
                dst_raw.append(np.interp(vm.ts, ped.ts, sm))
            bbar.append(vm.val["brake"]); tvm.append(vm.val["throttle"]); vspd.append(vm.val["vehicle_speed"])
        v, w = np.concatenate(vs), np.concatenate(ws)
        r = float((v * w).sum() / (w * w).sum()) if len(w) else float("nan")
        c = {"wheel_radius_m": r, "wheel_n": int(len(w))}
        # pressure with the pedal at rest (almost always with the car stopped) = automatic hold: the pressure
        # does not come from the foot, so those points are excluded from the pedal calibration
        xb, yb, sp = np.concatenate(braw), np.concatenate(bbar), np.concatenate(vspd)
        rest = float(np.median(xb[yb == 0])) if np.any(yb == 0) else float(np.min(xb))
        hold = (xb < rest + 0.01) & (yb > 0.5)        # almost always with the vehicle stopped (sp < 1 km/h)
        c["brake_rest_raw"], c["brake_hold_points"] = rest, int(hold.sum())
        c["brake_hold_stopped_points"] = int((hold & (sp < 1.0)).sum())
        for name, xs, ys in (("brake", braw, bbar), ("throttle", traw, tvm)):
            x, y = np.concatenate(xs), np.concatenate(ys)
            if name == "brake":
                x, y = x[~hold], y[~hold]
            a, b = np.polyfit(x, y, 1)
            pred = a * x + b
            ss = ((y - y.mean()) ** 2).sum()
            c[f"{name}_gain"], c[f"{name}_offset"] = float(a), float(b)
            c[f"{name}_r2"] = float(1 - ((y - pred) ** 2).sum() / ss) if ss > 0 else float("nan")
            c[f"{name}_n"] = int(len(x))
        cal[veh] = c
    return cal


# ------------------------------------------------------------------ vehicle_state
def build_state(sig: dict[str, Signal], cal: dict, hz: float = 100, policy: str = "linear",
                slip_thr: float = 0.10, spread_thr: float = 0.15, slip_min_ms: float = 100,
                slip_min_speed: float = 3.0) -> pd.DataFrame:
    period = int(1e9 / hz)
    start = max(sig[n].ts[0] for n in FAST)
    end = min(sig[n].ts[-1] for n in FAST)
    grid = np.arange(start, end + 1, period, dtype=np.int64)
    hzs = {n: SOURCES[n][2] for n in SOURCES}

    # pedals: anti-aliasing (average over the grid period) before realigning
    ped = sig["pedals"]
    ped_f = Signal(ped.ts, {k: box_average(ped.ts, v, period) for k, v in ped.val.items()})

    d = {"timestamp_ns": grid}
    d["speed_mps"] = align(grid, sig["pose"], "velocity.linear.x", policy, hzs["pose"])
    d["accel_x"] = align(grid, sig["pose"], "acceleration.linear.x", policy, hzs["pose"])
    d["accel_y"] = align(grid, sig["imu"], "acceleration.y", policy, hzs["imu"])
    d["yaw_rate"] = align(grid, sig["imu"], "angular_velocity.z", policy, hzs["imu"])
    d["steer_rad"] = align(grid, sig["steer"], "value", policy, hzs["steer"])
    k = cal["wheel_radius_m"] * 2 * math.pi / 60
    for wh in ("fl", "fr", "rl", "rr"):
        d[f"wheel_{wh}_mps"] = align(grid, sig["wheels"], f"{wh}_rpm", policy, hzs["wheels"]) * k
    wheels = np.vstack([d[f"wheel_{wh}_mps"] for wh in ("fl", "fr", "rl", "rr")])
    d["speed_wheels_mps"] = wheels.mean(axis=0)
    d["brake_raw"] = align(grid, ped_f, "brake_sensor", policy, hzs["pedals"])
    d["throttle_raw"] = align(grid, ped_f, "throttle_sensor", policy, hzs["pedals"])
    d["brake_bar"] = np.clip(cal["brake_gain"] * d["brake_raw"] + cal["brake_offset"], 0, None)
    # auto hold: pressure reported by vehicle_monitor (2 Hz, Hold) with the pedal at rest and the car stopped
    vm_bar = align(grid, sig["vm"], "brake", "hold", hzs["vm"])
    d["brake_hold"] = (vm_bar > 0.5) & (d["brake_raw"] < cal["brake_rest_raw"] + 0.01) & (np.abs(d["speed_mps"]) < 0.3)
    d["throttle"] = np.clip(cal["throttle_gain"] * d["throttle_raw"] + cal["throttle_offset"], 0, None)

    # wheel slip: wheels vs pose, and spread between the 4 wheels when the car drives straight
    d["slip_ratio"] = (d["speed_wheels_mps"] - d["speed_mps"]) / np.maximum(np.abs(d["speed_mps"]), 1.0)
    d["wheel_spread"] = (wheels.max(axis=0) - wheels.min(axis=0)) / np.maximum(d["speed_wheels_mps"], 1.0)
    n_min = max(1, int(round(slip_min_ms / 1000 * hz)))
    raw_flag = (np.abs(d["slip_ratio"]) > slip_thr) | ((d["wheel_spread"] > spread_thr) & (np.abs(d["yaw_rate"]) < 0.05))
    # below ~3 m/s the wheel encoders are coarse and lagging: no flag
    raw_flag &= np.abs(d["speed_mps"]) > slip_min_speed
    d["slip"] = runs_at_least(np.nan_to_num(raw_flag).astype(bool), n_min)

    for n in ("pose", "wheels", "pedals"):
        d[f"age_{n}_ms"] = age_ms(grid, sig[n].ts)
    return pd.DataFrame(d)
