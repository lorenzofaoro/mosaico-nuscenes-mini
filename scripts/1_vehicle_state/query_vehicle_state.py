"""Point 1, server-side queries on vehicle_state: filtering and grouping into intervals
(clusterize) are done by mosaicod, the client only receives the intervals.

  python scripts/1_vehicle_state/query_vehicle_state.py
  python scripts/1_vehicle_state/query_vehicle_state.py --gap-ms 500
"""
import argparse
import time

from mosaicolabs import MosaicoClient, Query, QueryOntologyCatalog, QuerySequence

from mosaico_nuscenes.ontology_nuscenes import VehicleMonitorV2 as VS

ap = argparse.ArgumentParser()
ap.add_argument("--gap-ms", type=int, default=300, help="two intervals closer than this are merged")
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=6726)
args = ap.parse_args()

SEQ = "nuscenes_mini_*__vehicle_state"   # without * it would be an exact name
QUERIES = {
    "brake > 5 bar": (QuerySequence().with_name_match(SEQ), VS.Q.brake_bar.gt(5.0)),
    "deceleration < -2 m/s2": (QuerySequence().with_name_match(SEQ), VS.Q.accel_x.lt(-2.0)),
    "suspected wheel slip": (QuerySequence().with_name_match(SEQ), VS.Q.slip.eq(True)),
    "automatic brake hold": (QuerySequence().with_name_match(SEQ), VS.Q.brake_hold.eq(True)),
    "deceleration < -1 at night": (QuerySequence().with_name_match(SEQ).with_user_metadata("is_night", eq=True),
                                    VS.Q.accel_x.lt(-1.0)),
    "deceleration < -1 in Boston": (QuerySequence().with_name_match(SEQ).with_user_metadata("city", eq="boston"),
                                    VS.Q.accel_x.lt(-1.0)),
}

with MosaicoClient.connect(args.host, args.port) as client:
    for name, (qs, expr) in QUERIES.items():
        t = time.time()
        resp = client.query(query=Query(qs, QueryOntologyCatalog().with_expression(expr)))
        lines = []
        for item in resp or []:
            t0 = client.sequence_handler(item.sequence.name).timestamp_ns_min
            for topic in item.topics:
                for c in topic.clusterize(clustering_dt_ns=args.gap_ms * 1_000_000):
                    a, b = (c.timerange.start - t0) / 1e9, (c.timerange.end - t0) / 1e9
                    lines.append(f"    {item.sequence.name.replace('nuscenes_mini_', '').replace('__vehicle_state', '')}"
                                 f"  {a:5.1f}-{b:5.1f} s  ({b - a:.1f} s)")
        print(f"{name}: {len(lines)} intervals in {1000 * (time.time() - t):.0f} ms")
        print("\n".join(lines) if lines else "    none")
