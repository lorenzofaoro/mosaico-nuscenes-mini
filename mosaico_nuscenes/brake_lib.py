"""Punto 2: frenate e causa candidata (euristica, non causalità).

Per ogni frenata guardiamo cosa c'era sul percorso che l'auto ha poi fatto davvero (dati registrati), tra `lookback` secondi prima dell'inizio
e 0,5 s dopo, usando le annotazioni 3D (2 Hz, interpolate per istanza) e la mappa vettoriale.
Cause candidate, in ordine di priorità per la causa principale:
  pedone       pedone in carreggiata (non sul marciapiede) sul percorso davanti entro ped_corridor m,
               oppure in movimento dritto davanti all'auto (chi attraversa prima di una svolta)
  veicolo      veicolo o ciclista non parcheggiato sul percorso entro veh_dist m, che si avvicina
               o è a meno di 2 s di distanza; oppure che entra nel percorso davanti a noi nei
               prossimi merge_horizon_s secondi (svolta, immissione: vehicle_merging)
  strisce      poligono ped_crossing davanti entro cross_dist metri
  ostacolo     coni o barriere (lavori) sul percorso o ai suoi lati (3 m) entro obst_dist metri
  strisce      (vedi sopra)
  stop         stop_line davanti entro stop_dist metri (semaforo se di tipo TRAFFIC_LIGHT;
               lo stato del semaforo non esiste nel dataset)
  curva        il percorso gira di almeno curve_deg gradi nei prossimi curve_len metri
  nessuna      nessuna regola soddisfatta: la categoria da guardare a occhio
Le distanze sono dal paraurti anteriore: la posa ego di nuScenes è sull'asse posteriore.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from shapely.geometry import LineString, Point

from .nusc_map import NuScenesMap, _coords, to_ego

FRONT_OFFSET_M = 3.3          # asse posteriore -> paraurti anteriore (Renault Zoe, circa)
CAUSES = ["pedone", "veicolo", "ostacolo", "strisce", "stop", "curva", "nessuna"]


@dataclass
class Params:
    decel: float = -1.0           # m/s^2: frenata se accel_x sotto
    brake_bar: float = 3.0        # oppure freno sopra (bar)
    v_min: float = 1.0            # m/s: sotto non è una frenata ma un'auto (quasi) ferma
    gap_ms: int = 300             # intervalli più vicini si fondono
    min_dur_s: float = 0.3
    lookback_s: float = 1.0
    ped_dist: float = 10.0
    ped_corridor: float = 25.0
    ped_half_width: float = 2.5
    veh_dist: float = 30.0
    veh_half_width: float = 1.5
    cross_dist: float = 20.0
    stop_dist: float = 20.0
    obst_dist: float = 20.0       # coni e barriere (lavori) sul percorso
    obst_half_width: float = 3.0     # i coni di un restringimento stanno ai lati della corsia
    curve_deg: float = 30.0       # curva: cambio di direzione del percorso nei prossimi curve_len metri
    curve_len: float = 20.0
    merge_dist: float = 45.0      # veicolo che entra nel nostro percorso più avanti (svolta, immissione)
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
    causes: dict = field(default_factory=dict)       # causa -> bool
    dist: dict = field(default_factory=dict)         # causa -> distanza minima (m) o None
    closing_speed: float | None = None
    stop_type: str = ""
    curve_deg: float = 0.0
    vehicle_merging: bool = False
    confidence: float = 0.0


# ------------------------------------------------------------------ intervalli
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


# ------------------------------------------------------------------ oggetti interpolati
def objects_at(kfs: list[Keyframe], t: int, max_extrap_ns: int = 500_000_000) -> dict:
    """Oggetti all'istante t: interpolazione lineare per istanza tra i due keyframe vicini."""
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


# ------------------------------------------------------------------ cause
def future_path(ego: EgoTrack, t: int, length: float) -> LineString:
    """Percorso che l'auto farà davvero (dati registrati): dalla posizione a t per `length` metri.
    Se l'auto si ferma prima, il percorso prosegue dritto nell'ultima direzione."""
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
    """Guarda lungo il percorso futuro dell'auto (non un rettangolo dritto: conta nelle curve)."""
    best = {c: None for c in CAUSES[:-1]}
    closing, stop_type, ped_lat = None, "", 0.0
    L = max(p.ped_corridor, p.veh_dist, p.cross_dist, p.stop_dist) + FRONT_OFFSET_M
    for t in np.arange(ev.start_ns - int(p.lookback_s * 1e9), ev.start_ns + 500_000_000 + 1, 250_000_000):
        # (lookback 1 s: oggetti visti poco prima; sono comunque tenuti solo se sul percorso davanti)
        t = int(t)
        x, y, yaw = ego.at(t)
        path = future_path(ego, t, L)
        v_ego = ego_speed_at(t)

        def along(px, py):
            """(distanza dal paraurti lungo il percorso, scostamento laterale)"""
            pt = Point(px, py)
            return path.project(pt) - FRONT_OFFSET_M, path.distance(pt)

        # oggetti: solo fino all'inizio frenata (il conducente reagisce a ciò che ha già visto)
        for o in (objects_at(kfs, t).values() if t <= ev.start_ns else []):
            s_, lat = along(o["x"], o["y"])
            s_ -= o.get("length", 0) / 2
            cat, attr = o["category"], o.get("attribute", "")
            if cat.startswith("human.pedestrian"):
                # pedone davanti, sul percorso (o dritto davanti e in movimento) e non sul marciapiede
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
                        v_obj = vx * math.cos(yaw) + vy * math.sin(yaw)   # componente lungo la marcia
                    cl = v_ego - v_obj
                    headway = s_ / max(v_ego, 0.5)
                    # conta se ci stiamo avvicinando o se siamo a meno di 2 s di distanza
                    if (cl > 0.5 or headway < 2.0) and (best["veicolo"] is None or s_ < best["veicolo"]):
                        best["veicolo"], closing = s_, cl
        if t not in (ev.start_ns, ev.start_ns + 250_000_000):
            continue      # la mappa è statica: conta solo ciò che è ancora davanti all'inizio frenata
        corridor = path.buffer(2.0)
        for layer, key, lim in (("ped_crossing", "strisce", p.cross_dist), ("stop_line", "stop", p.stop_dist)):
            for rec in m.near(layer, x, y, L):
                if not rec.geom.intersects(corridor):
                    continue
                if key == "stop" and path.distance(rec.geom.centroid) > 2.0:
                    continue      # stop line di un'altra corsia (es. senso opposto): il centro non è sul percorso
                inter = rec.geom.intersection(corridor)
                d = min(path.project(Point(c)) for c in _coords(inter)) - FRONT_OFFSET_M
                if 1.0 <= d <= lim and (best[key] is None or d < best[key]):
                    best[key] = d
                    if key == "stop":
                        stop_type = rec.attrs.get("stop_line_type", "")
    # veicolo che si immette: ora non è sul percorso, ma nei prossimi secondi ci entra davanti a noi
    # (dati registrati: sappiamo dove andrà). Tipico: auto che svolta e ci taglia la strada.
    pathm = future_path(ego, ev.start_ns, p.merge_dist + FRONT_OFFSET_M)
    now = objects_at(kfs, ev.start_ns)
    for tok, o in now.items():
        if not o["category"].startswith("vehicle.") or "parked" in o.get("attribute", "") \
                or "without_rider" in o.get("attribute", ""):
            continue
        if pathm.distance(Point(o["x"], o["y"])) < p.veh_half_width:
            continue      # già sul percorso: lo gestisce la regola "veicolo"
        for k in kfs:
            if not (ev.start_ns < k.ts <= ev.start_ns + p.merge_horizon_s * 1e9) or tok not in k.objs:
                continue
            q = k.objs[tok]
            pt = Point(q["x"], q["y"])
            ex_, ey_, _ = ego.at(k.ts)
            # davanti all'auto in QUEL momento (non rispetto a dove era a inizio frenata)
            s_m = pathm.project(pt) - pathm.project(Point(ex_, ey_)) - FRONT_OFFSET_M
            if pathm.distance(pt) < p.veh_half_width and 0 <= s_m <= p.merge_dist:
                if best["veicolo"] is None:
                    best["veicolo"], ev.vehicle_merging = s_m, True
                break

    # curva: di quanto gira il percorso tra 2 m e curve_len m davanti, a inizio frenata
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
            ev.confidence = 1 - min(best[c] / lim[c], 1) * 0.5           # 1 = vicinissimo, 0,5 = al limite
            if c == "pedone":
                ev.confidence *= 1 - 0.4 * min(ped_lat / p.ped_half_width, 1)  # pedone al bordo: meno sicuro
            if c == "curva":
                ev.confidence = min(1.0, ev.curve_deg / 90)
            ev.confidence = round(ev.confidence, 2)
            break
    else:
        ev.cause_main, ev.confidence = "nessuna", 0.0
    return ev


def describe_state(ev: Event, st_ts: np.ndarray, st: dict) -> Event:
    """Riempie i numeri della frenata da vehicle_state (array a 100 Hz)."""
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
