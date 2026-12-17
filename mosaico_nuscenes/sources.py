"""Data access for points 2-5, with the same interface from Mosaico or from the files.

ServerSource reads from mosaicod (the "real" path of the project); OfflineSource rebuilds
the same objects from the nuScenes files, to check that server and files give the same numbers.
Both return:
  state(scene)             -> (ts int64 [ns], dict field -> array) of vehicle_state at 100 Hz
  ego(scene)               -> brake_lib.EgoTrack (ego pose, 20 Hz)
  keyframes(scene)         -> list of brake_lib.Keyframe (3D annotations, 2 Hz)
  frame(scene, t)          -> (jpeg bytes, ts) of the CAM_FRONT frame closest to t, or (None, None)
  frames(scene, a, b)      -> list of (ts, jpeg bytes) CAM_FRONT in the window [a, b]
  lidar(scene, a, b)       -> list of (ts, N x 4 float32 array: x, y, z, intensity) in the window
"""
from __future__ import annotations

import numpy as np

# custom types must be registered before reading from the server (see the point 1 bug)
from .ontology_nuscenes import AnnotatedObjects, VehicleMonitorV2  # noqa: F401
from .nusc_io import LIDAR, NuScenesMini
from .nusc_map import yaw_from_quat_wxyz
from . import brake_lib as B

MS = 1_000_000
STATE_FIELDS = ["speed_mps", "accel_x", "accel_y", "yaw_rate", "steer_rad", "brake_bar", "throttle",
                "speed_wheels_mps", "slip", "brake_hold"]


class OfflineSource:
    def __init__(self, ds: NuScenesMini):
        from . import vehicle_state_lib as L
        self.ds = ds
        scenes = ds.scene_names()
        sig = {s: L.load_offline(ds, s) for s in scenes}
        veh = {s: ds.scene_metadata(s)["vehicle"] for s in scenes}
        cal = L.calibrate(sig, veh)
        self.st = {s: L.build_state(sig[s], cal[veh[s]]) for s in scenes}

    def state(self, s):
        d = self.st[s]
        return d.timestamp_ns.to_numpy(np.int64), {k: d[k].to_numpy(float) for k in STATE_FIELDS}

    def ego(self, s):
        recs = self.ds.sensor_records(s)[LIDAR]
        ps = [self.ds.ego_pose_of(r) for r in recs]
        return B.EgoTrack(np.array([r.timestamp_us * 1000 for r in recs]),
                          np.array([p["translation"][0] for p in ps]), np.array([p["translation"][1] for p in ps]),
                          np.unwrap([yaw_from_quat_wxyz(p["rotation"]) for p in ps]))

    def keyframes(self, s):
        return [B.Keyframe(k["timestamp_us"] * 1000, {o["instance_token"]: o for o in k["objects"]})
                for k in self.ds.objects_per_keyframe(s)]

    def frames(self, s, a, b, channel="CAM_FRONT"):
        out = []
        for r in self.ds.sensor_records(s)[channel]:
            t = r.timestamp_us * 1000
            f = self.ds.root / r.filename
            if a <= t <= b and f.exists():
                out.append((t, f.read_bytes()))
        return out

    def frame(self, s, t):
        fr = self.frames(s, t - 100 * MS, t + 100 * MS)
        if not fr:
            return None, None
        ts, data = min(fr, key=lambda x: abs(x[0] - t))
        return data, ts

    def lidar(self, s, a, b):
        out = []
        for r in self.ds.sensor_records(s)[LIDAR]:
            t = r.timestamp_us * 1000
            if a <= t <= b and (self.ds.root / r.filename).exists():
                out.append((t, self.ds.read_lidar(r)[:, :4].astype(np.float32)))
        return out


class ServerSource:
    def __init__(self, host="localhost", port=6726):
        from mosaicolabs import MosaicoClient
        self.client = MosaicoClient.connect(host, port)

    def topic(self, seq, name):
        sh = self.client.sequence_handler(seq)
        if sh is None:
            raise SystemExit(f"sequence {seq} not found")
        return sh.get_topic_handler(next(t for t in sh.topics if t.lstrip("/") == name))

    def state(self, s):
        ts, cols = [], {k: [] for k in STATE_FIELDS}
        for msg in self.topic(f"nuscenes_mini_{s}__vehicle_state", "vehicle_state").get_data_streamer():
            d = msg.get_data(VehicleMonitorV2)
            ts.append(msg.timestamp_ns)
            for k in STATE_FIELDS:
                cols[k].append(getattr(d, k))
        return np.array(ts, np.int64), {k: np.array(v, float) for k, v in cols.items()}

    def ego(self, s):
        from mosaicolabs import Pose
        ts, x, y, yaw = [], [], [], []
        for msg in self.topic(f"nuscenes_mini_{s}", "ego/pose").get_data_streamer():
            p = msg.get_data(Pose)
            q = p.orientation
            ts.append(msg.timestamp_ns); x.append(p.position.x); y.append(p.position.y)
            yaw.append(yaw_from_quat_wxyz((q.w, q.x, q.y, q.z)))
        return B.EgoTrack(np.array(ts, np.int64), np.array(x), np.array(y), np.unwrap(yaw))

    def keyframes(self, s):
        kfs = []
        for msg in self.topic(f"nuscenes_mini_{s}", "ann/objects").get_data_streamer():
            a = msg.get_data(AnnotatedObjects)
            objs = {}
            for i, tok in enumerate(a.instance_token):
                objs[tok] = {"instance_token": tok, "category": a.category[i], "attribute": a.attribute[i],
                             "x": a.x[i], "y": a.y[i], "z": a.z[i], "vx": a.vx[i], "vy": a.vy[i],
                             "length": a.length[i], "width": a.width[i], "height": a.height[i], "yaw": a.yaw[i]}
            kfs.append(B.Keyframe(msg.timestamp_ns, objs))
        return kfs

    def frames(self, s, a, b, channel="CAM_FRONT"):
        from mosaicolabs import CompressedImage
        return [(m.timestamp_ns, m.get_data(CompressedImage).data) for m in
                self.topic(f"nuscenes_mini_{s}", f"cam/{channel}").get_data_streamer(
                    start_timestamp_ns=a, end_timestamp_ns=b)]

    def frame(self, s, t):
        fr = self.frames(s, t - 100 * MS, t + 100 * MS)
        if not fr:
            return None, None
        ts, data = min(fr, key=lambda x: abs(x[0] - t))
        return data, ts

    def lidar(self, s, a, b):
        from mosaicolabs import futures
        out = []
        for m in self.topic(f"nuscenes_mini_{s}", f"lidar/{LIDAR}").get_data_streamer(
                start_timestamp_ns=a, end_timestamp_ns=b):
            d = m.get_data(futures.Lidar)
            out.append((m.timestamp_ns, np.stack([np.asarray(d.x, np.float32), np.asarray(d.y, np.float32),
                                                  np.asarray(d.z, np.float32),
                                                  np.asarray(d.intensity, np.float32)], axis=1)))
        return out


def write_derived(client, scene, product, topic_name, ontology, messages, topic_meta, replace, script):
    """Creates nuscenes_mini_<scene>__<product> with the metadata of the original sequence + provenance."""
    from mosaicolabs import SessionLevelErrorPolicy, TopicLevelErrorPolicy
    seq = f"nuscenes_mini_{scene}__{product}"
    if client.sequence_handler(seq) is not None:
        if not replace:
            print(f"{seq} already exists, skipping (use --replace)")
            return False
        client.sequence_delete(seq)
    meta = dict(client.sequence_handler(f"nuscenes_mini_{scene}").user_metadata)
    meta.update({"derived": True, "product": product, "source_sequence": f"nuscenes_mini_{scene}", "script": script})
    with client.sequence_create(sequence_name=seq, metadata=meta, on_error=SessionLevelErrorPolicy.Delete) as sw:
        tw = sw.topic_create(topic_name=topic_name, metadata=topic_meta, ontology_type=ontology,
                             on_error=TopicLevelErrorPolicy.Raise)
        for m in messages:
            tw.push(message=m)
    print(f"written {seq}/{topic_name}")
    return True
