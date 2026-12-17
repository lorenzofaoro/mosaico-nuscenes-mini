"""Conversion nuScenes -> Mosaico Message, topic by topic.

Each function returns a TopicSpec with the topic name, the ontology type,
the metadata and a generator of Messages already sorted in time.
The same code is used by scripts/0_ingestion/ingest.py (push to the server) and by scripts/0_ingestion/alignment_experiments.py --offline
(local construction of the DataFrame, to compare with the result read from Mosaico).

Timestamps: nuScenes gives one instant per measurement (microseconds, vehicle clock).
We use it both for Message.timestamp_ns (the index in Mosaico) and for Header.timestamp.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterator

import numpy as np
from mosaicolabs import (IMU, CompressedImage, Header, ImageFormat, Message,
                         MotionState, Point3d, Pose, Quaternion, Time, Vector3d,
                         Velocity, Acceleration)
from mosaicolabs import futures

Lidar, Radar = futures.Lidar, futures.Radar

from .nusc_io import CAMERAS, LIDAR, RADARS, NuScenesMini
from .ontology_nuscenes import (AnnotatedObjects, PedalSensors, PedestriansNearby, SteerAngle,
                               VehicleMonitor, WheelSpeeds)


@dataclass
class TopicSpec:
    name: str
    ontology: type
    nominal_hz: float
    metadata: dict
    messages: Callable[[], Iterator[Message]]
    heavy: bool = False          # images, LiDAR, radar
    group: str = "can"
    count: int = 0


def _ns(us: int) -> int:
    return int(us) * 1000


def _hdr(ts_ns: int, frame: str) -> Header:
    return Header(timestamp=Time.from_nanoseconds(ts_ns), frame_id=frame)


def _quat_wxyz(q) -> Quaternion:
    # nuScenes uses the order (w, x, y, z); Mosaico wants the fields x, y, z, w
    w, x, y, z = q
    return Quaternion(x=x, y=y, z=z, w=w)


def build_topics(ds: NuScenesMini, scene: str, can_root=None,
                 cameras=CAMERAS, lidar=True, radars=RADARS) -> list[TopicSpec]:
    recs = ds.sensor_records(scene)
    specs: list[TopicSpec] = []

    # ---------------------------------------------------------------- cameras ~12 Hz
    for ch in cameras:
        lst = recs[ch]

        def gen(lst=lst, ch=ch):
            for r in lst:
                ts = _ns(r.timestamp_us)
                yield Message(timestamp_ns=ts, data=CompressedImage(
                    header=_hdr(ts, ch), data=ds.read_bytes(r), format=ImageFormat.JPEG))
        specs.append(TopicSpec(f"cam/{ch}", CompressedImage, 12,
                               {"sensor": ch, "modality": "camera", "source": "nuscenes"},
                               gen, heavy=True, group="camera", count=len(lst)))

    # ---------------------------------------------------------------- LiDAR 20 Hz
    if lidar:
        lst = recs[LIDAR]

        def gen_lidar(lst=lst):
            for r in lst:
                ts = _ns(r.timestamp_us)
                p = ds.read_lidar(r)
                yield Message(timestamp_ns=ts, data=Lidar(
                    header=_hdr(ts, LIDAR), x=p[:, 0].tolist(), y=p[:, 1].tolist(),
                    z=p[:, 2].tolist(), intensity=p[:, 3].tolist()))
        specs.append(TopicSpec(f"lidar/{LIDAR}", Lidar, 20,
                               {"sensor": LIDAR, "modality": "lidar", "model": "Velodyne HDL-32E"},
                               gen_lidar, heavy=True, group="lidar", count=len(lst)))

    # ego pose at each LiDAR sweep (20 Hz, from localization): metadata only, always loaded
    def gen_ego(lst=recs[LIDAR]):
        for r in lst:
            ts = _ns(r.timestamp_us)
            e = ds.ego_pose_of(r)
            yield Message(timestamp_ns=ts, data=Pose(
                header=_hdr(ts, "map"), position=Point3d(x=e["translation"][0], y=e["translation"][1], z=e["translation"][2]),
                orientation=_quat_wxyz(e["rotation"])))
    specs.append(TopicSpec("ego/pose", Pose, 20, {"frame": "map", "source": "ego_pose"},
                           gen_ego, group="ego", count=len(recs[LIDAR])))

    # ---------------------------------------------------------------- radar ~13 Hz
    for ch in radars:
        lst = recs[ch]

        def gen_radar(lst=lst, ch=ch):
            for r in lst:
                ts = _ns(r.timestamp_us)
                p = ds.read_radar(r)
                f = lambda k: p[k].astype(np.float32).tolist()
                yield Message(timestamp_ns=ts, data=Radar(
                    header=_hdr(ts, ch), x=f("x"), y=f("y"), z=f("z"), rcs=f("rcs"),
                    vx=f("vx"), vy=f("vy"), vx_comp=f("vx_comp"), vy_comp=f("vy_comp")))
        specs.append(TopicSpec(f"radar/{ch}", Radar, 13,
                               {"sensor": ch, "modality": "radar", "model": "Continental ARS 408-21"},
                               gen_radar, heavy=True, group="radar", count=len(lst)))

    # ---------------------------------------------------------------- CAN bus
    imu = ds.can(scene, "ms_imu", can_root)

    def gen_imu():
        for m in imu:
            ts = _ns(m["utime"])
            yield Message(timestamp_ns=ts, data=IMU(
                header=_hdr(ts, "imu"),
                acceleration=Vector3d(x=m["linear_accel"][0], y=m["linear_accel"][1], z=m["linear_accel"][2]),
                angular_velocity=Vector3d(x=m["rotation_rate"][0], y=m["rotation_rate"][1], z=m["rotation_rate"][2]),
                orientation=_quat_wxyz(m["q"])))
    specs.append(TopicSpec("can/imu", IMU, 100, {"can_message": "ms_imu"}, gen_imu, count=len(imu)))

    pose = ds.can(scene, "pose", can_root)

    def gen_pose():
        for m in pose:
            ts = _ns(m["utime"])
            yield Message(timestamp_ns=ts, data=MotionState(
                header=_hdr(ts, "ego"), target_frame_id="ego",
                pose=Pose(position=Point3d(x=m["pos"][0], y=m["pos"][1], z=m["pos"][2]),
                          orientation=_quat_wxyz(m["orientation"])),
                velocity=Velocity(linear=Vector3d(x=m["vel"][0], y=m["vel"][1], z=m["vel"][2]),
                                  angular=Vector3d(x=m["rotation_rate"][0], y=m["rotation_rate"][1],
                                                   z=m["rotation_rate"][2])),
                acceleration=Acceleration(linear=Vector3d(x=m["accel"][0], y=m["accel"][1],
                                                          z=m["accel"][2]))))
    specs.append(TopicSpec("can/pose", MotionState, 50,
                           {"can_message": "pose", "note": "accel.x < 0 = deceleration"},
                           gen_pose, count=len(pose)))

    steer = ds.can(scene, "steeranglefeedback", can_root)

    def gen_steer():
        for m in steer:
            ts = _ns(m["utime"])
            yield Message(timestamp_ns=ts, data=SteerAngle(header=_hdr(ts, "ego"), value=m["value"]))
    specs.append(TopicSpec("can/steer", SteerAngle, 100, {"can_message": "steeranglefeedback",
                                                          "unit": "rad"}, gen_steer, count=len(steer)))

    vm = ds.can(scene, "vehicle_monitor", can_root)

    def gen_vm():
        for m in vm:
            ts = _ns(m["utime"])
            yield Message(timestamp_ns=ts, data=VehicleMonitor(
                header=_hdr(ts, "ego"), brake=m["brake"], brake_switch=m["brake_switch"],
                throttle=m["throttle"], steering=m["steering"], vehicle_speed=m["vehicle_speed"],
                yaw_rate=m["yaw_rate"], left_signal=m["left_signal"], right_signal=m["right_signal"]))
    specs.append(TopicSpec("can/vehicle_monitor", VehicleMonitor, 2,
                           {"can_message": "vehicle_monitor", "brake_unit": "bar",
                            "speed_unit": "km/h"}, gen_vm, count=len(vm)))

    # fast CAN messages for vehicle_state (point 1)
    zvi = ds.can(scene, "zoe_veh_info", can_root)

    def gen_wheels():
        for m in zvi:
            ts = _ns(m["utime"])
            yield Message(timestamp_ns=ts, data=WheelSpeeds(
                header=_hdr(ts, "ego"), fl_rpm=m["FL_wheel_speed"], fr_rpm=m["FR_wheel_speed"],
                rl_rpm=m["RL_wheel_speed"], rr_rpm=m["RR_wheel_speed"],
                longitudinal_accel=m["longitudinal_accel"], transversal_accel=m["transversal_accel"],
                odom_speed=m["odom_speed"], steer_corrected=m["steer_corrected"]))
    specs.append(TopicSpec("can/wheels", WheelSpeeds, 100,
                           {"can_message": "zoe_veh_info", "wheel_unit": "rpm"}, gen_wheels, count=len(zvi)))

    zs = ds.can(scene, "zoesensors", can_root)

    def gen_pedals():
        for m in zs:
            ts = _ns(m["utime"])
            yield Message(timestamp_ns=ts, data=PedalSensors(
                header=_hdr(ts, "ego"), brake_sensor=m["brake_sensor"], throttle_sensor=m["throttle_sensor"]))
    specs.append(TopicSpec("can/pedals", PedalSensors, 930,
                           {"can_message": "zoesensors", "unit": "raw 0-1",
                            "note": "steering_sensor excluded because constant"}, gen_pedals, count=len(zs)))

    # ---------------------------------------------------------------- annotations 2 Hz
    peds = ds.pedestrians_per_keyframe(scene)

    def gen_peds():
        for p in peds:
            ts = _ns(p["timestamp_us"])
            yield Message(timestamp_ns=ts, data=PedestriansNearby(
                header=_hdr(ts, "ego"), count=p["count"], min_distance_m=p["min_distance_m"]))
    specs.append(TopicSpec("ann/pedestrians", PedestriansNearby, 2,
                           {"source": "sample_annotation", "note": "ground truth at keyframes"},
                           gen_peds, group="ann", count=len(peds)))
    objs = ds.objects_per_keyframe(scene)

    def gen_objs():
        for k in objs:
            ts = _ns(k["timestamp_us"])
            o = k["objects"]
            col = lambda key: [ob[key] for ob in o]
            yield Message(timestamp_ns=ts, data=AnnotatedObjects(
                header=_hdr(ts, "map"), count=len(o),
                instance_token=col("instance_token"), category=col("category"), attribute=col("attribute"),
                x=col("x"), y=col("y"), z=col("z"), width=col("width"), length=col("length"),
                height=col("height"), yaw=col("yaw"), vx=col("vx"), vy=col("vy"),
                num_lidar_pts=col("num_lidar_pts")))
    specs.append(TopicSpec("ann/objects", AnnotatedObjects, 2,
                           {"source": "sample_annotation", "frame": "map",
                            "note": "parallel lists, velocity as in the devkit box_velocity"},
                           gen_objs, group="ann", count=len(objs)))
    return specs
