"""Punto 4: catalogo di query nominate, usato da scripts/4_queries/run_query_catalog.py (stampa) e scripts/5_clips/export_clips.py (clip).

Ogni query ha due forme equivalenti:
  server   QuerySequence (nome + metadati) + espressioni sull'ontologia, eseguite da mosaicod
  offline  la stessa condizione in pandas sui CSV prodotti con --source offline (per il confronto)
I metadati (is_night, is_rain, city...) sono copiati nelle sequence derivate, quindi si può
filtrare per contesto anche sugli eventi.
"""
from dataclasses import dataclass, field
from typing import Callable, Optional

from .ontology_nuscenes import BrakeEvent as BE, PedCrossingEvent as PC, VehicleMonitorV2 as VS

PRODUCTS = {  # prodotto -> (topic, tipo, CSV offline)
    "brake_events": ("events/brake", BE, "out/frenate/eventi_offline.csv"),
    "ped_crossing_events": ("events/ped_crossing", PC, "out/strisce/eventi_offline.csv"),
    "vehicle_state": ("vehicle_state", VS, None),
}


@dataclass
class NamedQuery:
    title: str
    product: Optional[str]                        # None = solo metadati (sequence originali)
    meta: dict = field(default_factory=dict)      # chiave -> (operatore, valore)
    exprs: Callable = lambda: []                  # () -> lista di espressioni .Q (server)
    offline: Callable = lambda df: df.index == df.index   # df -> maschera (offline)
    clip_gap_ms: int = 300


Q = {
    "scene_notte": NamedQuery("Scene di notte", None, {"is_night": ("eq", True)}),
    "scene_pioggia": NamedQuery("Scene dopo la pioggia", None, {"is_rain": ("eq", True)}),
    "frenate_tutte": NamedQuery("Tutte le frenate", "brake_events", {}, lambda: [BE.Q.v_start.gt(0.0)]),
    "frenate_notte": NamedQuery("Frenate di notte", "brake_events", {"is_night": ("eq", True)},
                                lambda: [BE.Q.v_start.gt(0.0)]),
    "frenate_pioggia": NamedQuery("Frenate dopo la pioggia", "brake_events", {"is_rain": ("eq", True)},
                                  lambda: [BE.Q.v_start.gt(0.0)]),
    "frenate_boston_forti": NamedQuery("Frenate forti (< -2 m/s2) a Boston", "brake_events",
                                       {"city": ("eq", "boston")}, lambda: [BE.Q.peak_decel.lt(-2.0)],
                                       lambda df: df.peak_decel < -2.0),
    "frenate_rigenerative": NamedQuery("Frenate senza pedale (rigenerative)", "brake_events", {},
                                       lambda: [BE.Q.used_pedal.eq(False)], lambda df: ~df.used_pedal.astype(bool)),
    "frenate_per_pedone": NamedQuery("Frenate con causa candidata 'pedone'", "brake_events", {},
                                     lambda: [BE.Q.cause_main.eq("pedone")], lambda df: df.cause_main == "pedone"),
    "frenate_veicolo_si_immette": NamedQuery("Frenate per un veicolo che si immette", "brake_events", {},
                                             lambda: [BE.Q.vehicle_merging.eq(True)],
                                             lambda df: df.vehicle_merging.astype(bool)),
    "frenate_senza_causa": NamedQuery("Frenate senza causa evidente", "brake_events", {},
                                      lambda: [BE.Q.cause_main.eq("nessuna")], lambda df: df.cause_main == "nessuna"),
    "pedoni_strisce_auto_in_moto": NamedQuery("Pedone sulle strisce con l'auto in movimento", "ped_crossing_events",
                                              {}, lambda: [PC.Q.already_stopped.eq(False)],
                                              lambda df: ~df.already_stopped.astype(bool)),
    "pedoni_strisce_notte": NamedQuery("Pedone sulle strisce di notte", "ped_crossing_events",
                                       {"is_night": ("eq", True)}, lambda: [PC.Q.v_min.geq(0.0)]),
    "slittamento_in_frenata": NamedQuery("Slittamento durante una decelerazione", "vehicle_state", {},
                                         lambda: [VS.Q.slip.eq(True), VS.Q.accel_x.lt(-1.0)],
                                         lambda df: df.slip.astype(bool) & (df.accel_x < -1.0)),
    "pedale_premuto_in_moto": NamedQuery("Freno > 5 bar con l'auto in movimento", "vehicle_state", {},
                                         lambda: [VS.Q.brake_bar.gt(5.0), VS.Q.speed_mps.gt(1.0)],
                                         lambda df: (df.brake_bar > 5.0) & (df.speed_mps > 1.0)),
}


def server_query(name):
    """Costruisce la Query di mosaicolabs per una query del catalogo."""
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
