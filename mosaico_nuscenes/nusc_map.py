"""Mappa vettoriale di nuScenes (map expansion v1.3) senza devkit: poligoni shapely + indice spaziale.

I JSON stanno in <root>/maps/expansion/<location>.json. Le coordinate sono in metri nel frame
"map" della location, lo stesso di ego_pose e sample_annotation: niente conversioni.

Layer usati dal progetto:
  ped_crossing  strisce pedonali (poligoni)
  stop_line     linee di arresto (poligoni) con stop_line_type: PED_CROSSING, TRAFFIC_LIGHT,
                STOP_SIGN, YIELD, TURN_STOP
  traffic_light posizione dei semafori (linee). ATTENZIONE: nessuno stato rosso/verde nel dataset
  walkway, carpark_area, lane, road_segment (is_intersection) per il contesto

Uso:
  m = NuScenesMap(root, "boston-seaport")
  m.near("ped_crossing", x, y, radius=30)          -> lista di record con .geom (shapely)
  m.ahead("ped_crossing", ego_xy, ego_yaw, 40, 4)  -> record nel corridoio davanti, con distanza
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree

POLYGON_LAYERS = ["ped_crossing", "stop_line", "walkway", "carpark_area", "lane", "road_segment"]
LINE_LAYERS = ["traffic_light"]


@dataclass
class MapRecord:
    layer: str
    token: str
    geom: object                       # shapely Polygon o LineString
    attrs: dict = field(default_factory=dict)


class NuScenesMap:
    def __init__(self, root: str | Path, location: str):
        f = Path(root).expanduser() / "maps" / "expansion" / f"{location}.json"
        if not f.exists():
            raise FileNotFoundError(f"{f} mancante: scarica ed estrai nuScenes-map-expansion-v1.3.zip in <root>/maps")
        raw = json.loads(f.read_text())
        self.location = location
        node = {n["token"]: (n["x"], n["y"]) for n in raw["node"]}
        poly = {}
        for p in raw["polygon"]:
            holes = [[node[t] for t in h["node_tokens"]] for h in p.get("holes", [])]
            poly[p["token"]] = Polygon([node[t] for t in p["exterior_node_tokens"]], holes)
        line = {l["token"]: LineString([node[t] for t in l["node_tokens"]]) for l in raw["line"]}

        self.layers: dict[str, list[MapRecord]] = {}
        for layer in POLYGON_LAYERS:
            recs = []
            for r in raw[layer]:
                g = poly[r["polygon_token"]]
                if not g.is_valid:
                    g = g.buffer(0)
                attrs = {k: v for k, v in r.items() if k not in ("token", "polygon_token")
                         and not isinstance(v, (list, dict))}
                recs.append(MapRecord(layer, r["token"], g, attrs))
            self.layers[layer] = recs
        for layer in LINE_LAYERS:
            self.layers[layer] = [MapRecord(layer, r["token"], line[r["line_token"]],
                                            {"traffic_light_type": r.get("traffic_light_type")})
                                  for r in raw[layer]]
        self._tree = {k: STRtree([r.geom for r in v]) for k, v in self.layers.items()}

    # ------------------------------------------------------------------ ricerche
    def near(self, layer: str, x: float, y: float, radius: float) -> list[MapRecord]:
        recs = self.layers[layer]
        p = Point(x, y)
        idx = self._tree[layer].query(p.buffer(radius))
        return [recs[i] for i in idx if recs[i].geom.distance(p) <= radius]

    def contains(self, layer: str, x: float, y: float, margin: float = 0.0) -> list[MapRecord]:
        """Record del layer che contengono il punto (con margine in metri)."""
        p = Point(x, y)
        recs = self.layers[layer]
        idx = self._tree[layer].query(p.buffer(max(margin, 1e-6)))
        return [recs[i] for i in idx if recs[i].geom.distance(p) <= margin]

    def ahead(self, layer: str, ego_xy, ego_yaw: float, length: float = 40.0,
              half_width: float = 4.0, rear_offset: float = 0.0) -> list[tuple[MapRecord, float]]:
        """Record che intersecano il corridoio davanti all'ego, con distanza longitudinale (m).

        La distanza è misurata lungo la direzione di marcia dal punto ego (asse posteriore in
        nuScenes) al bordo più vicino del record. rear_offset sposta l'origine in avanti,
        per esempio al paraurti anteriore.
        """
        corridor = corridor_polygon(ego_xy, ego_yaw, length, half_width, rear_offset)
        recs = self.layers[layer]
        out = []
        for i in self._tree[layer].query(corridor):
            g = recs[i].geom
            if not g.intersects(corridor):
                continue
            inter = g.intersection(corridor)
            xs = [to_ego(px, py, ego_xy, ego_yaw)[0] for px, py in _coords(inter)]
            out.append((recs[i], max(0.0, min(xs) - rear_offset)))
        return sorted(out, key=lambda t: t[1])


# ---------------------------------------------------------------------- geometria
def yaw_from_quat_wxyz(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def to_ego(px: float, py: float, ego_xy, ego_yaw: float) -> tuple[float, float]:
    """Punto mappa -> frame ego 2D (x avanti, y sinistra)."""
    dx, dy = px - ego_xy[0], py - ego_xy[1]
    c, s = math.cos(ego_yaw), math.sin(ego_yaw)
    return c * dx + s * dy, -s * dx + c * dy


def corridor_polygon(ego_xy, ego_yaw, length, half_width, rear_offset=0.0) -> Polygon:
    c, s = math.cos(ego_yaw), math.sin(ego_yaw)
    pts = []
    for lx, ly in [(rear_offset, -half_width), (rear_offset + length, -half_width),
                   (rear_offset + length, half_width), (rear_offset, half_width)]:
        pts.append((ego_xy[0] + c * lx - s * ly, ego_xy[1] + s * lx + c * ly))
    return Polygon(pts)


def _coords(g):
    if g.is_empty:
        return []
    if hasattr(g, "geoms"):
        return [c for part in g.geoms for c in _coords(part)]
    if isinstance(g, Polygon):
        return list(g.exterior.coords)
    return list(g.coords)
