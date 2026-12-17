"""Carica in Mosaico le scene di nuScenes mini con i timestamp nativi di ogni sensore.

Una sequence per scena (nuscenes_mini_scene-0061, ...). Ogni sensore è un topic separato
con la sua frequenza: niente ricampionamento in ingestion, l'allineamento si fa dopo (04).

Esempi:
  python scripts/0_ingestion/ingest.py --root ~/data/nuscenes --scenes scene-0061          # una scena, tutto
  python scripts/0_ingestion/ingest.py --root ~/data/nuscenes --light                       # tutte, senza LiDAR e radar
  python scripts/0_ingestion/ingest.py --root ~/data/nuscenes --scenes scene-0061 --replace # ricarica
  python scripts/0_ingestion/ingest.py --root ~/data/nuscenes --replace                     # punto 0: tutto, tutte le scene
  python scripts/0_ingestion/ingest.py --root ~/data/nuscenes --replace --cameras CAM_FRONT # come sopra, una sola camera

Metadati della sequence: descrizione, location, ora locale e tag booleani (is_night, is_rain, ...)
usati dalle query del punto 4. Non si possono modificare dopo: per cambiarli serve --replace.
"""
import argparse
import time

from mosaicolabs import MosaicoClient, SessionLevelErrorPolicy, TopicLevelErrorPolicy

from mosaico_nuscenes.nusc_io import CAMERAS, RADARS, NuScenesMini
from mosaico_nuscenes.nusc_messages import build_topics

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="cartella con v1.0-mini/, samples/, sweeps/, can_bus/")
ap.add_argument("--scenes", nargs="*", help="default: tutte le 10 scene di mini")
ap.add_argument("--light", action="store_true", help="solo CAM_FRONT, niente LiDAR e radar")
ap.add_argument("--cameras", nargs="*", help="camere da caricare (default: tutte e 6), es. --cameras CAM_FRONT")
ap.add_argument("--no-lidar", action="store_true")
ap.add_argument("--no-radar", action="store_true")
ap.add_argument("--replace", action="store_true", help="cancella la sequence se esiste già")
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=6726)
args = ap.parse_args()

ds = NuScenesMini(args.root)
scenes = args.scenes or ds.scene_names()
cams = ["CAM_FRONT"] if args.light else (args.cameras or CAMERAS)
unknown = set(cams) - set(CAMERAS)
if unknown:
    raise SystemExit(f"camere sconosciute: {unknown}; valide: {CAMERAS}")
lidar = not (args.light or args.no_lidar)
radars = [] if (args.light or args.no_radar) else RADARS

with MosaicoClient.connect(args.host, args.port) as client:
    existing = set(client.list_sequences())
    for scene in scenes:
        seq_name = f"nuscenes_mini_{scene}"
        if seq_name in existing:
            if not args.replace:
                print(f"{seq_name} esiste già, salto (usa --replace)")
                continue
            client.sequence_delete(seq_name)

        specs = build_topics(ds, scene, cameras=cams, lidar=lidar, radars=radars)
        meta = ds.scene_metadata(scene)
        meta["cameras"] = ",".join(cams)
        meta["topics_hz"] = {s.name.replace("/", "_"): s.nominal_hz for s in specs}
        t0 = time.time()
        with client.sequence_create(sequence_name=seq_name, metadata=meta,
                                    on_error=SessionLevelErrorPolicy.Delete) as sw:
            for spec in specs:
                tw = sw.topic_create(topic_name=spec.name, metadata=spec.metadata,
                                     ontology_type=spec.ontology,
                                     on_error=TopicLevelErrorPolicy.Raise)
                n, t1 = 0, time.time()
                for msg in spec.messages():
                    tw.push(message=msg)
                    n += 1
                print(f"  {seq_name} {spec.name:28s} {n:6d} msg  {time.time() - t1:5.1f}s")
        print(f"{seq_name}: fatto in {time.time() - t0:.0f}s")
