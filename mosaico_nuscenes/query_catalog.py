"""Point 4: catalogue of named queries, used by scripts/4_queries/run_query_catalog.py (printing) and scripts/5_clips/export_clips.py (clips).

Each query has two equivalent forms:
  server   QuerySequence (name + metadata) + expressions on the ontology, run by mosaicod
  offline  the same condition in pandas on the CSVs produced with --source offline (for comparison)
The metadata (is_night, is_rain, city...) is copied into the derived sequences, so events can
also be filtered by context.

Query names and cause values stay in Italian (cause values are stored on the server):
frenate = braking, notte = night, pioggia = rain, pedone = pedestrian, veicolo = vehicle,
strisce = crosswalk, nessuna = none, slittamento = wheel slip.
"""
from dataclasses import dataclass, field
from typing import Callable, Optional

from .ontology_nuscenes import BrakeEvent as BE, PedCrossingEvent as PC, VehicleMonitorV2 as VS

PRODUCTS = {  # product -> (topic, type, offline CSV)
    "brake_events": ("events/brake", BE, "out/frenate/eventi_offline.csv"),
    "ped_crossing_events": ("events/ped_crossing", PC, "out/strisce/eventi_offline.csv"),
    "vehicle_state": ("vehicle_state", VS, None),
}


@dataclass
class NamedQuery:
    title: str
    product: Optional[str]                        # None = metadata only (original sequences)
    meta: dict = field(default_factory=dict)      # key -> (operator, value)
    exprs: Callable = lambda: []                  # () -> list of .Q expressions (server)
    offline: Callable = lambda df: df.index == df.index   # df -> mask (offline)
    clip_gap_ms: int = 300


Q = {
    "scene_notte": NamedQuery("Night scenes", None, {"is_night": ("eq", True)}),
    "scene_pioggia": NamedQuery("Scenes after rain", None, {"is_rain": ("eq", True)}),
    "frenate_tutte": NamedQuery("All braking events", "brake_events", {}, lambda: [BE.Q.v_start.gt(0.0)]),
    "frenate_notte": NamedQuery("Braking at night", "brake_events", {"is_night": ("eq", True)},
                                lambda: [BE.Q.v_start.gt(0.0)]),
    "frenate_pioggia": NamedQuery("Braking after rain", "brake_events", {"is_rain": ("eq", True)},
                                  lambda: [BE.Q.v_start.gt(0.0)]),
    "frenate_boston_forti": NamedQuery("Hard braking (< -2 m/s2) in Boston", "brake_events",
                                       {"city": ("eq", "boston")}, lambda: [BE.Q.peak_decel.lt(-2.0)],
                                       lambda df: df.peak_decel < -2.0),
    "frenate_rigenerative": NamedQuery("Braking without pedal (regenerative)", "brake_events", {},
                                       lambda: [BE.Q.used_pedal.eq(False)], lambda df: ~df.used_pedal.astype(bool)),
    "frenate_per_pedone": NamedQuery("Braking with candidate cause 'pedestrian'", "brake_events", {},
                                     lambda: [BE.Q.cause_main.eq("pedone")], lambda df: df.cause_main == "pedone"),
    "frenate_veicolo_si_immette": NamedQuery("Braking for a vehicle merging in", "brake_events", {},
                                             lambda: [BE.Q.vehicle_merging.eq(True)],
                                             lambda df: df.vehicle_merging.astype(bool)),
    "frenate_senza_causa": NamedQuery("Braking with no evident cause", "brake_events", {},
                                      lambda: [BE.Q.cause_main.eq("nessuna")], lambda df: df.cause_main == "nessuna"),
    "pedoni_strisce_auto_in_moto": NamedQuery("Pedestrian on crosswalk with the car moving", "ped_crossing_events",
                                              {}, lambda: [PC.Q.already_stopped.eq(False)],
                                              lambda df: ~df.already_stopped.astype(bool)),
    "pedoni_strisce_notte": NamedQuery("Pedestrian on crosswalk at night", "ped_crossing_events",
                                       {"is_night": ("eq", True)}, lambda: [PC.Q.v_min.geq(0.0)]),
    "slittamento_in_frenata": NamedQuery("Wheel slip during deceleration", "vehicle_state", {},
                                         lambda: [VS.Q.slip.eq(True), VS.Q.accel_x.lt(-1.0)],
                                         lambda df: df.slip.astype(bool) & (df.accel_x < -1.0)),
    "pedale_premuto_in_moto": NamedQuery("Brake > 5 bar with the car moving", "vehicle_state", {},
                                         lambda: [VS.Q.brake_bar.gt(5.0), VS.Q.speed_mps.gt(1.0)],
                                         lambda df: (df.brake_bar > 5.0) & (df.speed_mps > 1.0)),
}


def server_query(name):
    """Builds the mosaicolabs Query for a catalogue query."""
    from mosaicolabs import Query, QueryOntologyCatalog, QuerySequence
    nq = Q[name]
    qs = QuerySequence().with_name_match(f"nuscenes_mini_*__{nq.product}" if nq.product
                                         else "nuscenes_mini_scene-####")
    for k, (op, v) in nq.meta.items():
        qs = qs.with_user_metadata(k, **{op: v})
    exprs = nq.exprs()
    if not exprs:
        return Query(qs)
    cat = QueryOntologyCatalog()
    for e in exprs:
        cat = cat.with_expression(e)
    return Query(qs, cat)
