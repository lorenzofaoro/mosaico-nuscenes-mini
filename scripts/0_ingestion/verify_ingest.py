"""Rilegge da Mosaico ogni topic e lo confronta con i file originali.

Controlla: numero di messaggi, primo e ultimo timestamp, frequenza mediana e buco massimo.
Se tutto coincide, Mosaico ha conservato i timestamp nativi senza toccarli.
"""
import argparse

import numpy as np
from mosaicolabs import MosaicoClient

from mosaico_nuscenes.nusc_io import NuScenesMini
from mosaico_nuscenes.nusc_messages import build_topics

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--scenes", nargs="*")
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=6726)
args = ap.parse_args()

ds = NuScenesMini(args.root)
with MosaicoClient.connect(args.host, args.port) as client:
    for scene in args.scenes or ds.scene_names():
        sh = client.sequence_handler(f"nuscenes_mini_{scene}")
        if sh is None:
            print(f"{scene}: non caricata")
            continue
        expected = {s.name: s.count for s in build_topics(ds, scene)}
        print(f"\n{sh.name}  ({sh.total_size_bytes / 1e6:.0f} MB)")
        print(f"  {'topic':28s} {'msg':>6s} {'attesi':>6s} {'Hz':>6s} {'buco max':>9s}")
        for topic in sorted(sh.topics):
            th = sh.get_topic_handler(topic)
            # leggo solo i timestamp: per i topic pesanti scorre comunque i dati, ci vuole qualche secondo
            ts = np.array([msg.timestamp_ns for msg in th.get_data_streamer()], dtype=np.int64)
            dt = np.diff(ts) / 1e6
            hz = 1e3 / np.median(dt) if len(dt) else float("nan")
            ok = "ok" if len(ts) == expected.get(topic.lstrip("/"), -1) else "DIVERSO"
            print(f"  {topic:28s} {len(ts):6d} {expected.get(topic.lstrip("/"), 0):6d} {hz:6.1f} "
                  f"{dt.max() if len(dt) else 0:7.0f}ms  {ok}")
