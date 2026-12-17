"""Punto 4: ricerche per contesto e contenuto, eseguite da mosaicod (catalogo in query_catalog.py).

Esempi: "frenate di notte", "frenate dopo la pioggia", "pedone sulle strisce con l'auto in
movimento", "frenate senza causa evidente". Il server filtra sulle sequence (nome e metadati) e sul
contenuto dei topic (ontologia), poi raggruppa in intervalli con clusterize. Il client riceve solo
gli intervalli e legge gli eventi trovati per stamparli.

Prima servono 06 (vehicle_state), 07 (frenate) e 08 (strisce).
  python scripts/4_queries/run_query_catalog.py                          # tutte le query sul server
  python scripts/4_queries/run_query_catalog.py --only frenate_notte pedoni_strisce_auto_in_moto
  python scripts/4_queries/run_query_catalog.py --offline --root ~/data/nuscenes   # stessa logica sui CSV offline
"""
import argparse
import time

import pandas as pd

from mosaico_nuscenes import query_catalog as C

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="*")
ap.add_argument("--offline", action="store_true")
ap.add_argument("--root")
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=6726)
args = ap.parse_args()
names = args.only or list(C.Q)


def short(seq):
    return seq.replace("nuscenes_mini_", "").split("__")[0]


def grouped(lines):
    """Righe identiche = stesso istante e stesse strisce ma pedoni diversi: una riga con il conteggio."""
    out = {}
    for ln in lines:
        out[ln] = out.get(ln, 0) + 1
    return [ln + (f"  ({c} pedoni insieme)" if c > 1 else "") for ln, c in out.items()]


def describe(product, d):
    if product == "brake_events":
        return (f"{d.cause_main:9s}{' (si immette)' if getattr(d, 'vehicle_merging', False) else ''} "
                f"{d.v_start * 3.6:3.0f}->{d.v_min * 3.6:3.0f} km/h, picco {d.peak_decel:5.2f} m/s2, "
                f"pedale {'sì' if d.used_pedal else 'no'}")
    if product == "ped_crossing_events":
        rt = "-" if d.reaction_time_s is None or d.reaction_time_s != d.reaction_time_s else f"{d.reaction_time_s:+.1f} s"
        return (f"strisce a {d.dist_to_crossing_m:4.1f} m, auto {d.v_at_entry * 3.6:3.0f} km/h, "
                f"min {d.v_min * 3.6:3.0f} km/h, reazione {rt}")
    return ""


# ------------------------------------------------------------------ server
def run_server():
    from mosaicolabs import MosaicoClient
    with MosaicoClient.connect(args.host, args.port) as client:
        for n in names:
            nq = C.Q[n]
            t = time.time()
            resp = client.query(query=C.server_query(n))
            dt = 1000 * (time.time() - t)
            lines, seqs = [], set()
            for item in resp or []:
                seqs.add(short(item.sequence.name))
                if nq.product is None:
                    continue
                sh = client.sequence_handler(item.sequence.name)
                t0 = client.sequence_handler(f"nuscenes_mini_{short(item.sequence.name)}__vehicle_state")
                t0 = t0.timestamp_ns_min if t0 else sh.timestamp_ns_min
                topic_name, otype, _ = C.PRODUCTS[nq.product]
                th = sh.get_topic_handler(next(x for x in sh.topics if x.lstrip("/") == topic_name))
                for topic in item.topics:
                    for c in topic.clusterize(clustering_dt_ns=nq.clip_gap_ms * 1_000_000):
                        a, b = (c.timerange.start - t0) / 1e9, (c.timerange.end - t0) / 1e9
                        if nq.product == "vehicle_state":
                            lines.append(f"    {short(item.sequence.name)}  {a:5.1f}-{b:5.1f} s")
                            continue
                        for msg in th.get_data_streamer(start_timestamp_ns=c.timerange.start,
                                                        end_timestamp_ns=c.timerange.end + 1):
                            lines.append(f"    {short(item.sequence.name)}  {(msg.timestamp_ns - t0) / 1e9:5.1f} s  "
                                         f"{describe(nq.product, msg.get_data(otype))}")
            what = "sequence" if nq.product is None else ("intervalli" if nq.product == "vehicle_state" else "eventi")
            k = len(seqs) if nq.product is None else len(lines)
            print(f"\n[{n}] {nq.title}: {k} {what} in {dt:.0f} ms (query server)"
                  + (f"  ->  {', '.join(sorted(seqs))}" if seqs else ""))
            print("\n".join(grouped(lines)) if lines else ("" if nq.product is None else "    nessuno"))


# ------------------------------------------------------------------ offline
def run_offline():
    if not args.root:
        raise SystemExit("--offline richiede --root")
    from mosaico_nuscenes.nusc_io import NuScenesMini
    from mosaico_nuscenes import brake_lib as B
    ds = NuScenesMini(args.root)
    meta = pd.DataFrame([ds.scene_metadata(s) for s in ds.scene_names()]).set_index("scene")
    state = None
    for n in names:
        nq = C.Q[n]
        ok = pd.Series(True, index=meta.index)
        for k, (op, v) in nq.meta.items():
            ok &= {"eq": meta[k] == v, "gt": meta[k] > v, "lt": meta[k] < v}[op]
        scenes = set(meta.index[ok])
        if nq.product is None:
            print(f"\n[{n}] {nq.title}: {len(scenes)} sequence  ->  {', '.join(sorted(scenes))}")
            continue
        if nq.product == "vehicle_state":
            if state is None:
                from mosaico_nuscenes.sources import OfflineSource
                state = OfflineSource(ds).st
            lines = []
            for s in sorted(scenes):
                d = state[s]
                for a, b in B.intervals_from_mask(d.timestamp_ns.to_numpy(), nq.offline(d).to_numpy(), nq.clip_gap_ms * 1_000_000):
                    t0 = d.timestamp_ns.iloc[0]
                    lines.append(f"    {s}  {(a - t0) / 1e9:5.1f}-{(b - t0) / 1e9:5.1f} s")
            print(f"\n[{n}] {nq.title}: {len(lines)} intervalli (offline)")
            print("\n".join(lines) if lines else "    nessuno")
            continue
        df = pd.read_csv(C.PRODUCTS[nq.product][2])
        df = df[df.scene.isin(scenes)]
        df = df[nq.offline(df)]
        print(f"\n[{n}] {nq.title}: {len(df)} eventi (offline)")
        lines = [f"    {r.scene}  {getattr(r, 't_start_s', getattr(r, 't_s', 0.0)):5.1f} s  {describe(nq.product, r)}"
                 for r in df.itertuples()]
        print("\n".join(grouped(lines)))
        if not len(df):
            print("    nessuno")


run_offline() if args.offline else run_server()
