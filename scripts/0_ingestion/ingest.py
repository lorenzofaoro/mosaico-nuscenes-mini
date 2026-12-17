"""Loads the nuScenes mini scenes into Mosaico with the native timestamps of every sensor.

One sequence per scene (nuscenes_mini_scene-0061, ...). Each sensor is a separate topic
with its own rate: no resampling at ingestion, alignment happens later.

Examples:
  python scripts/0_ingestion/ingest.py --root ~/data/nuscenes --scenes scene-0061          # one scene, everything
  python scripts/0_ingestion/ingest.py --root ~/data/nuscenes --light                       # all, without LiDAR and radar
  python scripts/0_ingestion/ingest.py --root ~/data/nuscenes --scenes scene-0061 --replace # reload
  python scripts/0_ingestion/ingest.py --root ~/data/nuscenes --replace                     # point 0: everything, all scenes
  python scripts/0_ingestion/ingest.py --root ~/data/nuscenes --replace --cameras CAM_FRONT # as above, one camera only

Sequence metadata: description, location, local hour and boolean tags (is_night, is_rain, ...)
used by the point 4 queries. They cannot be changed afterwards: changing them needs --replace.
"""
import argparse
import time

from mosaicolabs import MosaicoClient, SessionLevelErrorPolicy, TopicLevelErrorPolicy

from mosaico_nuscenes.nusc_io import CAMERAS, RADARS, NuScenesMini
from mosaico_nuscenes.nusc_messages import build_topics

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="folder with v1.0-mini/, samples/, sweeps/, can_bus/")
ap.add_argument("--scenes", nargs="*", help="default: all 10 mini scenes")
ap.add_argument("--light", action="store_true", help="CAM_FRONT only, no LiDAR and radar")
ap.add_argument("--cameras", nargs="*", help="cameras to load (default: all 6), e.g. --cameras CAM_FRONT")
ap.add_argument("--no-lidar", action="store_true")
ap.add_argument("--no-radar", action="store_true")
ap.add_argument("--replace", action="store_true", help="delete the sequence if it already exists")
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=6726)
args = ap.parse_args()

ds = NuScenesMini(args.root)
scenes = args.scenes or ds.scene_names()
cams = ["CAM_FRONT"] if args.light else (args.cameras or CAMERAS)
unknown = set(cams) - set(CAMERAS)
if unknown:
    raise SystemExit(f"unknown cameras: {unknown}; valid: {CAMERAS}")
lidar = not (args.light or args.no_lidar)
radars = [] if (args.light or args.no_radar) else RADARS

with MosaicoClient.connect(args.host, args.port) as client:
    existing = set(client.list_sequences())
    for scene in scenes:
        seq_name = f"nuscenes_mini_{scene}"
        if seq_name in existing:
            if not args.replace:
                print(f"{seq_name} already exists, skipping (use --replace)")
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
        print(f"{seq_name}: done in {time.time() - t0:.0f}s")
