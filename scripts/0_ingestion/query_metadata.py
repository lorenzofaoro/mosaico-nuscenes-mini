"""Test of the server-side queries on sequence metadata (end of point 0).

  python scripts/0_ingestion/query_metadata.py
Expected with nuScenes mini: night = scene-1077, scene-1094, scene-1100; rain = scene-1094.
"""
import argparse

from mosaicolabs import MosaicoClient, Query, QuerySequence

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=6726)
args = ap.parse_args()

TESTS = {
    "night": QuerySequence().with_user_metadata("is_night", eq=True),
    "rain": QuerySequence().with_user_metadata("is_rain", eq=True),
    "Boston": QuerySequence().with_user_metadata("city", eq="boston"),
    "after 17:00": QuerySequence().with_user_metadata("hour_local", gt=17),
}

with MosaicoClient.connect(args.host, args.port) as client:
    for label, q in TESTS.items():
        resp = client.query(query=Query(q))
        names = sorted(item.sequence.name for item in resp) if resp else []
        print(f"{label:12s} {len(names)} sequences: {', '.join(n.replace('nuscenes_mini_', '') for n in names)}")
