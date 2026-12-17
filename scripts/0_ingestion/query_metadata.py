"""Prova delle query lato server sui metadati di sequence (fine del punto 0).

  python scripts/0_ingestion/query_metadata.py
Atteso con nuScenes mini: notte = scene-1077, scene-1094, scene-1100; pioggia = scene-1094.
"""
import argparse

from mosaicolabs import MosaicoClient, Query, QuerySequence

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=6726)
args = ap.parse_args()

PROVE = {
    "notte": QuerySequence().with_user_metadata("is_night", eq=True),
    "pioggia": QuerySequence().with_user_metadata("is_rain", eq=True),
    "Boston": QuerySequence().with_user_metadata("city", eq="boston"),
    "dopo le 17": QuerySequence().with_user_metadata("hour_local", gt=17),
}

with MosaicoClient.connect(args.host, args.port) as client:
    for nome, q in PROVE.items():
        resp = client.query(query=Query(q))
        nomi = sorted(item.sequence.name for item in resp) if resp else []
        print(f"{nome:12s} {len(nomi)} sequence: {', '.join(n.replace('nuscenes_mini_', '') for n in nomi)}")
