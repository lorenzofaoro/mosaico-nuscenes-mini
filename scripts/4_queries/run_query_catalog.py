"""Point 4: searches by context and content, run by mosaicod (catalogue in mosaico_nuscenes/query_catalog.py).

Examples: "braking at night", "braking after rain", "pedestrian on the crosswalk with the car
moving", "braking with no evident cause". The server filters on the sequences (name and metadata) and on
the content of the topics (ontology), then groups the matches into intervals with clusterize. The client
only receives the intervals and reads the events found, to print them.

Requires points 1 (vehicle_state), 2 (braking) and 3 (crosswalks) first.
  python scripts/4_queries/run_query_catalog.py                          # all queries on the server
  python scripts/4_queries/run_query_catalog.py --only frenate_notte pedoni_strisce_auto_in_moto
  python scripts/4_queries/run_query_catalog.py --offline --root ~/data/nuscenes   # same logic on the offline CSVs
"""
import argparse
import time

import pandas as pd

from mosaico_nuscenes import query_catalog as C
from mosaico_nuscenes.brake_lib import CAUSE_EN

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
    """Identical lines = same instant and same crosswalk but different pedestrians: one line with the count."""
    out = {}
    for ln in lines:
        out[ln] = out.get(ln, 0) + 1
    return [ln + (f"  ({c} pedestrians together)" if c > 1 else "") for ln, c in out.items()]


def describe(product, d):
    if product == "brake_events":
        cause = CAUSE_EN.get(d.cause_main, d.cause_main) + (" (merging)" if getattr(d, "vehicle_merging", False) else "")
        return (f"{cause:21s} "
                f"{d.v_start * 3.6:3.0f}->{d.v_min * 3.6:3.0f} km/h, peak {d.peak_decel:5.2f} m/s2, "
                f"pedal {'yes' if d.used_pedal else 'no'}")
    if product == "ped_crossing_events":
        rt = "-" if d.reaction_time_s is None or d.reaction_time_s != d.reaction_time_s else f"{d.reaction_time_s:+.1f} s"
        return (f"crosswalk at {d.dist_to_crossing_m:4.1f} m, car {d.v_at_entry * 3.6:3.0f} km/h, "
                f"min {d.v_min * 3.6:3.0f} km/h, reaction {rt}")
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
            what = "sequences" if nq.product is None else ("intervals" if nq.product == "vehicle_state" else "events")
            k = len(seqs) if nq.product is None else len(lines)
            print(f"\n[{n}] {nq.title}: {k} {what} in {dt:.0f} ms (server query)"
                  + (f"  ->  {', '.join(sorted(seqs))}" if seqs else ""))
            print("\n".join(grouped(lines)) if lines else ("" if nq.product is None else "    none"))


# ------------------------------------------------------------------ offline
def run_offline():
    if not args.root:
        raise SystemExit("--offline requires --root")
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
            print(f"\n[{n}] {nq.title}: {len(scenes)} sequences  ->  {', '.join(sorted(scenes))}")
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
            print(f"\n[{n}] {nq.title}: {len(lines)} intervals (offline)")
            print("\n".join(lines) if lines else "    none")
            continue
        df = pd.read_csv(C.PRODUCTS[nq.product][2])
        df = df[df.scene.isin(scenes)]
        df = df[nq.offline(df)]
        print(f"\n[{n}] {nq.title}: {len(df)} events (offline)")
        lines = [f"    {r.scene}  {getattr(r, 't_start_s', getattr(r, 't_s', 0.0)):5.1f} s  {describe(nq.product, r)}"
                 for r in df.itertuples()]
        print("\n".join(grouped(lines)))
        if not len(df):
            print("    none")


run_offline() if args.offline else run_server()
