"""Point 2: braking events and candidate cause (a heuristic, not causality).

For each braking event we look at what was on the path the car actually drove next (recorded data), from `lookback` seconds before the start
to 0.5 s after, using the 3D annotations (2 Hz, interpolated per instance) and the vector map.
Candidate causes, in priority order for the main cause (values stored in Italian):
  pedone       pedestrian: on the road (not on the sidewalk) on the path ahead within ped_corridor m,
  (pedestrian) or moving straight ahead of the car (someone crossing before a turn)
  veicolo      vehicle: vehicle or cyclist, not parked, on the path within veh_dist m, closing in
  (vehicle)    or less than 2 s ahead; or entering the path ahead of us in the
               next merge_horizon_s seconds (turn, merging: vehicle_merging)
  ostacolo     obstacle: cones or barriers (road works) on the path or beside it (3 m) within obst_dist m
  strisce      crosswalk: ped_crossing polygon ahead within cross_dist metres
  stop         stop_line ahead within stop_dist metres (traffic light if of type TRAFFIC_LIGHT;
               the traffic light state does not exist in the dataset)
  curva        curve: the path turns by at least curve_deg degrees in the next curve_len metres
  nessuna      none: no rule matched, the category to check by eye
Distances are from the front bumper: the nuScenes ego pose is on the rear axle.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from shapely.geometry import LineString, Point

from .nusc_map import NuScenesMap, _coords, to_ego

FRONT_OFFSET_M = 3.3          # rear axle -> front bumper (Renault Zoe, approx.)
CAUSES = ["pedone", "veicolo", "ostacolo", "strisce", "stop", "curva", "nessuna"]
# English labels for display (the Italian values are what is stored on the server)
CAUSE_EN = {"pedone": "pedestrian", "veicolo": "vehicle", "ostacolo": "obstacle", "strisce": "crosswalk",
            "stop": "stop line", "curva": "curve", "nessuna": "none"}


@dataclass
class Params:
    decel: float = -1.0           # m/s^2: braking if accel_x below
    brake_bar: float = 3.0        # or brake above (bar)
    v_min: float = 1.0            # m/s: below this it is not braking but a (nearly) stopped car
    gap_ms: int = 300             # closer intervals are merged
    min_dur_s: float = 0.3
    lookback_s: float = 1.0
    ped_dist: float = 10.0
    ped_corridor: float = 25.0
    ped_half_width: float = 2.5
    veh_dist: float = 30.0
    veh_half_width: float = 1.5
    cross_dist: float = 20.0
    stop_dist: float = 20.0
    obst_dist: float = 20.0       # cones and barriers (road works) on the path
    obst_half_width: float = 3.0     # the cones of a lane narrowing are at the sides of the lane
    curve_deg: float = 30.0       # curve: change of direction of the path in the next curve_len metres
    curve_len: float = 20.0
    merge_dist: float = 45.0      # vehicle entering our path further ahead (turn, merging)
    merge_horizon_s: float = 6.0


@dataclass
class EgoTrack:
    ts: np.ndarray
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray               # unwrap

    def at(self, t):
        return (float(np.interp(t, self.ts, self.x)), float(np.interp(t, self.ts, self.y)),
                float(np.interp(t, self.ts, self.yaw)))


@dataclass
class Keyframe:
    ts: int
    objs: dict                    # instance_token -> dict(category, x, y, vx, vy, length, attribute)


@dataclass
class Event:
    scene: str
    start_ns: int
    end_ns: int
    duration_s: float = 0.0
    peak_decel: float = 0.0
    v_start: float = 0.0
    v_min: float = 0.0
    stopped: bool = False
    brake_max_bar: float = 0.0
    used_pedal: bool = False
    cause_main: str = "nessuna"
    causes: dict = field(default_factory=dict)       # cause -> bool
    dist: dict = field(default_factory=dict)         # cause -> minimum distance (m) or None
    closing_speed: float | None = None
    stop_type: str = ""
    curve_deg: float = 0.0
    vehicle_merging: bool = False
    confidence: float = 0.0


# ------------------------------------------------------------------ intervals
def intervals_from_mask(ts: np.ndarray, mask: np.ndarray, gap_ns: int) -> list[tuple[int, int]]:
    t = ts[mask]
    if len(t) == 0:
        return []
    cut = np.where(np.diff(t) > gap_ns)[0]
    return list(zip(np.r_[t[0], t[cut + 1]], np.r_[t[cut], t[-1]]))


def merge(intervals, gap_ns):
    out = []
    for a, b in sorted(intervals):
        if out and a - out[-1][1] <= gap_ns:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


# ------------------------------------------------------------------ interpolated objects
def objects_at(kfs: list[Keyframe], t: int, max_extrap_ns: int = 500_000_000) -> dict:
    """Objects at instant t: linear interpolation per instance between the two nearest keyframes."""
    if not kfs:
        return {}
    tss = np.array([k.ts for k in kfs])
    j = int(np.searchsorted(tss, t))
    if j == 0 or j == len(kfs):
        k = kfs[0] if j == 0 else kfs[-1]
        return dict(k.objs) if abs(k.ts - t) <= max_extrap_ns else {}
    k0, k1 = kfs[j - 1], kfs[j]
    w = (t - k0.ts) / max(k1.ts - k0.ts, 1)
    out = {}
    for tok in set(k0.objs) | set(k1.objs):
        a, b = k0.objs.get(tok), k1.objs.get(tok)
        if a and b:
            o = dict(a)
            for key in ("x", "y", "vx", "vy"):
                if a[key] is not None and b[key] is not None and not (math.isnan(a[key]) or math.isnan(b[key])):
                    o[key] = a[key] + w * (b[key] - a[key])
            out[tok] = o
        else:
            o = a or b
            near = k0.ts if a else k1.ts
            if abs(near - t) <= max_extrap_ns:
                out[tok] = o
    return out


# ------------------------------------------------------------------ causes
def future_path(ego: EgoTrack, t: int, length: float) -> LineString:
    """Path the car will actually drive (recorded data): from the position at t for `length` metres.
    If the car stops earlier, the path continues straight in the last direction."""
    i0 = int(np.searchsorted(ego.ts, t))
    x0, y0, yaw0 = ego.at(t)
    pts, dist = [(x0, y0)], 0.0
    for i in range(i0, len(ego.ts)):
        px, py = ego.x[i], ego.y[i]
        d = math.hypot(px - pts[-1][0], py - pts[-1][1])
        if d < 0.05:
            continue
        dist += d
        pts.append((px, py))
        if dist >= length:
            break
    if dist < length:
        if len(pts) >= 2:
            yaw = math.atan2(pts[-1][1] - pts[-2][1], pts[-1][0] - pts[-2][0]) if dist > 1 else yaw0
        else:
            yaw = yaw0
        rest = length - dist
        pts.append((pts[-1][0] + rest * math.cos(yaw), pts[-1][1] + rest * math.sin(yaw)))
    return LineString(pts)


def assign_cause(ev: Event, ego: EgoTrack, kfs: list[Keyframe], m: NuScenesMap, ego_speed_at,
                 p: Params) -> Event:
    """Looks along the future path of the car (not a straight rectangle: it matters in curves)."""
    best = {c: None for c in CAUSES[:-1]}
    closing, stop_type, ped_lat = None, "", 0.0
    L = max(p.ped_corridor, p.veh_dist, p.cross_dist, p.stop_dist) + FRONT_OFFSET_M
    for t in np.arange(ev.start_ns - int(p.lookback_s * 1e9), ev.start_ns + 500_000_000 + 1, 250_000_000):
        # (lookback 1 s: objects seen shortly before; they are kept only if on the path ahead)
        t = int(t)
        x, y, yaw = ego.at(t)
        path = future_path(ego, t, L)
        v_ego = ego_speed_at(t)

        def along(px, py):
            """(distance from the bumper along the path, lateral offset)"""
            pt = Point(px, py)
            return path.project(pt) - FRONT_OFFSET_M, path.distance(pt)

        # objects: only up to the start of braking (the driver reacts to what they have already seen)
        for o in (objects_at(kfs, t).values() if t <= ev.start_ns else []):
            s_, lat = along(o["x"], o["y"])
            s_ -= o.get("length", 0) / 2
            cat, attr = o["category"], o.get("attribute", "")
            if cat.startswith("human.pedestrian"):
                # pedestrian ahead, on the path (or straight ahead and moving) and not on the sidewalk
                ex, ey = to_ego(o["x"], o["y"], (x, y), yaw)
                straight = 0 <= ex - FRONT_OFFSET_M <= p.ped_corridor and abs(ey) < p.ped_half_width and "moving" in attr
                if straight and not (0 <= s_ <= p.ped_corridor and lat < p.ped_half_width):
                    s_, lat = ex - FRONT_OFFSET_M, abs(ey)
                if 0 <= s_ <= p.ped_corridor and lat < p.ped_half_width and not m.contains("walkway", o["x"], o["y"]):
                    if best["pedone"] is None or s_ < best["pedone"]:
                        best["pedone"], ped_lat = s_, lat
            elif cat.startswith(("movable_object.barrier", "movable_object.trafficcone")):
                if 0 <= s_ <= p.obst_dist and lat < p.obst_half_width:
                    best["ostacolo"] = s_ if best["ostacolo"] is None else min(best["ostacolo"], s_)
            elif cat.startswith("vehicle.") and "parked" not in attr and "without_rider" not in attr:
                if 0 <= s_ <= p.veh_dist and lat < p.veh_half_width:
                    vx, vy = o.get("vx"), o.get("vy")
                    v_obj = 0.0
                    if vx is not None and not math.isnan(vx):
                        v_obj = vx * math.cos(yaw) + vy * math.sin(yaw)   # component along the driving direction
                    cl = v_ego - v_obj
                    headway = s_ / max(v_ego, 0.5)
                    # counts if we are closing in or less than 2 s behind
                    if (cl > 0.5 or headway < 2.0) and (best["veicolo"] is None or s_ < best["veicolo"]):
                        best["veicolo"], closing = s_, cl
        if t not in (ev.start_ns, ev.start_ns + 250_000_000):
            continue      # the map is static: only what is still ahead at the start of braking counts
        corridor = path.buffer(2.0)
        for layer, key, lim in (("ped_crossing", "strisce", p.cross_dist), ("stop_line", "stop", p.stop_dist)):
            for rec in m.near(layer, x, y, L):
                if not rec.geom.intersects(corridor):
                    continue
                if key == "stop" and path.distance(rec.geom.centroid) > 2.0:
                    continue      # stop line of another lane (e.g. opposite direction): its centre is not on the path
                inter = rec.geom.intersection(corridor)
                d = min(path.project(Point(c)) for c in _coords(inter)) - FRONT_OFFSET_M
                if 1.0 <= d <= lim and (best[key] is None or d < best[key]):
                    best[key] = d
                    if key == "stop":
                        stop_type = rec.attrs.get("stop_line_type", "")
    # vehicle merging in: not on the path now, but it enters it ahead of us in the next seconds
    # (recorded data: we know where it will go). Typical case: a car turning and cutting us off.
    pathm = future_path(ego, ev.start_ns, p.merge_dist + FRONT_OFFSET_M)
    now = objects_at(kfs, ev.start_ns)
    for tok, o in now.items():
        if not o["category"].startswith("vehicle.") or "parked" in o.get("attribute", "") \
                or "without_rider" in o.get("attribute", ""):
            continue
        if pathm.distance(Point(o["x"], o["y"])) < p.veh_half_width:
            continue      # already on the path: handled by the "veicolo" rule
        for k in kfs:
            if not (ev.start_ns < k.ts <= ev.start_ns + p.merge_horizon_s * 1e9) or tok not in k.objs:
                continue
            q = k.objs[tok]
            pt = Point(q["x"], q["y"])
            ex_, ey_, _ = ego.at(k.ts)
            # ahead of the car at THAT moment (not relative to where it was at the start of braking)
            s_m = pathm.project(pt) - pathm.project(Point(ex_, ey_)) - FRONT_OFFSET_M
            if pathm.distance(pt) < p.veh_half_width and 0 <= s_m <= p.merge_dist:
                if best["veicolo"] is None:
                    best["veicolo"], ev.vehicle_merging = s_m, True
                break

    # curve: how much the path turns between 2 m and curve_len m ahead, at the start of braking
    path0 = future_path(ego, ev.start_ns, p.curve_len + 2)
    a0, a1 = path0.interpolate(0.5), path0.interpolate(2.0)
    b0, b1 = path0.interpolate(p.curve_len), path0.interpolate(p.curve_len + 2)
    h0 = math.atan2(a1.y - a0.y, a1.x - a0.x)
    h1 = math.atan2(b1.y - b0.y, b1.x - b0.x)
    ev.curve_deg = abs(math.degrees((h1 - h0 + math.pi) % (2 * math.pi) - math.pi))
    if ev.curve_deg >= p.curve_deg and ego_speed_at(ev.start_ns) > 2.0:
        best["curva"] = p.curve_len
    ev.causes = {c: best[c] is not None for c in CAUSES[:-1]}
    ev.dist = best
    ev.closing_speed = closing
    ev.stop_type = stop_type
    lim = {"pedone": p.ped_corridor, "veicolo": p.merge_dist if ev.vehicle_merging else p.veh_dist, "ostacolo": p.obst_dist, "strisce": p.cross_dist,
           "stop": p.stop_dist, "curva": p.curve_len}
    for c in CAUSES[:-1]:
        if ev.causes[c]:
            ev.cause_main = c
            ev.confidence = 1 - min(best[c] / lim[c], 1) * 0.5           # 1 = very close, 0.5 = at the limit
            if c == "pedone":
                ev.confidence *= 1 - 0.4 * min(ped_lat / p.ped_half_width, 1)  # pedestrian at the edge: less certain
            if c == "curva":
                ev.confidence = min(1.0, ev.curve_deg / 90)
            ev.confidence = round(ev.confidence, 2)
            break
    else:
        ev.cause_main, ev.confidence = "nessuna", 0.0
    return ev


def describe_state(ev: Event, st_ts: np.ndarray, st: dict) -> Event:
    """Fills in the numbers of the braking event from vehicle_state (100 Hz arrays)."""
    m = (st_ts >= ev.start_ns) & (st_ts <= ev.end_ns)
    if not m.any():
        return ev
    i0 = int(np.argmax(m))
    ev.duration_s = (ev.end_ns - ev.start_ns) / 1e9
    ev.peak_decel = float(np.nanmin(st["accel_x"][m]))
    ev.v_start = float(st["speed_mps"][i0])
    after = (st_ts >= ev.start_ns) & (st_ts <= ev.end_ns + 1_000_000_000)
    ev.v_min = float(np.nanmin(st["speed_mps"][after]))
    ev.stopped = ev.v_min < 0.3
    ev.brake_max_bar = float(np.nanmax(st["brake_bar"][m]))
    ev.used_pedal = ev.brake_max_bar > 1.0
    return ev
