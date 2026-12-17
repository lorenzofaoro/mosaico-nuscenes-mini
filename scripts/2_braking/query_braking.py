"""Point 2, server-side queries on the braking events (after scripts/2_braking/find_braking_events.py).

  python scripts/2_braking/query_braking.py
"""
import argparse
import time

from mosaicolabs import MosaicoClient, Query, QueryOntologyCatalog, QuerySequence

from mosaico_nuscenes.brake_lib import CAUSE_EN
from mosaico_nuscenes.ontology_nuscenes import BrakeEvent as BE

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=6726)
args = ap.parse_args()

SEQ = "nuscenes_mini_*__brake_events"
QUERIES = {
    "no evident cause": (QuerySequence().with_name_match(SEQ), [BE.Q.cause_main.eq("nessuna")]),
    "pedestrian on the path": (QuerySequence().with_name_match(SEQ), [BE.Q.has_pedestrian.eq(True)]),
    "vehicle ahead closer than 10 m": (QuerySequence().with_name_match(SEQ), [BE.Q.dist_vehicle_m.lt(10.0)]),
    "without pedal (regenerative)": (QuerySequence().with_name_match(SEQ), [BE.Q.used_pedal.eq(False)]),
    "hard (< -2 m/s2)": (QuerySequence().with_name_match(SEQ), [BE.Q.peak_decel.lt(-2.0)]),
    "in Boston": (QuerySequence().with_name_match(SEQ).with_user_metadata("city", eq="boston"), [BE.Q.v_start.gt(0.0)]),
}

with MosaicoClient.connect(args.host, args.port) as client:
    for name, (qs, exprs) in QUERIES.items():
        cat = QueryOntologyCatalog()
        for e in exprs:
            cat = cat.with_expression(e)
        t = time.time()
        resp = client.query(query=Query(qs, cat))
        hits = []
        for item in resp or []:
            sh = client.sequence_handler(item.sequence.name)
            scene = item.sequence.name.replace("nuscenes_mini_", "").replace("__brake_events", "")
            for topic in item.topics:
                for c in topic.clusterize(clustering_dt_ns=1):
                    for msg in sh.get_topic_handler(next(x for x in sh.topics if x.lstrip("/") == "events/brake")) \
                            .get_data_streamer(start_timestamp_ns=c.timerange.start, end_timestamp_ns=c.timerange.end + 1):
                        e = msg.get_data(BE)
                        hits.append(f"    {scene}  {CAUSE_EN.get(e.cause_main, e.cause_main):10s} {e.v_start * 3.6:3.0f}->{e.v_min * 3.6:3.0f} km/h  "
                                    f"peak {e.peak_decel:5.2f} m/s2  brake {e.brake_max_bar:4.1f} bar")
        print(f"{name}: {len(hits)} braking events in {1000 * (time.time() - t):.0f} ms")
        print("\n".join(hits) if hits else "    none")
