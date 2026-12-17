"""Custom types for the nuScenes CAN signals and derived data that have no equivalent in the Mosaico ontology."""
from typing import Optional

from mosaicolabs import HeaderMixin, MosaicoField, MosaicoType, Serializable


class VehicleMonitor(Serializable, HeaderMixin):
    """CAN 'vehicle_monitor' (nominal 2 Hz, with gaps up to 1 s)."""
    brake: MosaicoType.float32            # brake pressure in bar, 0-126
    brake_switch: MosaicoType.int32       # 1 not pressed, 2 pressed, 3 confirmed
    throttle: MosaicoType.float32         # 0-1000
    steering: MosaicoType.float32         # steering wheel degrees
    vehicle_speed: MosaicoType.float32    # km/h
    yaw_rate: MosaicoType.float32         # degrees/s
    left_signal: Optional[MosaicoType.int32] = MosaicoField(default=None, nullable=True)
    right_signal: Optional[MosaicoType.int32] = MosaicoField(default=None, nullable=True)


class SteerAngle(Serializable, HeaderMixin):
    """CAN 'steeranglefeedback' (100 Hz): steering angle in radians, >0 to the left."""
    value: MosaicoType.float32


class PedestriansNearby(Serializable, HeaderMixin):
    """Summary of the official annotations per keyframe (2 Hz): no detector, it is ground truth."""
    count: MosaicoType.int32
    min_distance_m: MosaicoType.float32


# --------------------------------------------------------------- added in point 0
class WheelSpeeds(Serializable, HeaderMixin):
    """CAN 'zoe_veh_info' (100 Hz): speed of the 4 wheels in rpm, plus accelerations.

    The conversion to m/s (wheel radius) is calibrated on the pose in point 1, not here:
    ingestion stores the raw data.
    """
    fl_rpm: MosaicoType.float32
    fr_rpm: MosaicoType.float32
    rl_rpm: MosaicoType.float32
    rr_rpm: MosaicoType.float32
    longitudinal_accel: MosaicoType.float32   # m/s^2
    transversal_accel: MosaicoType.float32    # m/s^2
    odom_speed: MosaicoType.float32           # km/h, coarse resolution
    steer_corrected: MosaicoType.float32      # degrees


class PedalSensors(Serializable, HeaderMixin):
    """CAN 'zoesensors' (~930 Hz): raw 0-1 brake and throttle sensors.

    brake_sensor at rest ~0.185, maximum ~0.42. steering_sensor is constant: not stored.
    """
    brake_sensor: MosaicoType.float32
    throttle_sensor: MosaicoType.float32


class AnnotatedObjects(Serializable, HeaderMixin):
    """All 3D annotations of a keyframe (2 Hz), as parallel lists (Lidar style).

    Global map coordinates ('map' frame), the same as the map expansion polygons.
    Element i of each list describes object i. Velocity as in the devkit
    (difference between previous and next annotation of the same instance), NaN if missing.
    """
    count: MosaicoType.int32
    instance_token: MosaicoType.list_(MosaicoType.string)
    category: MosaicoType.list_(MosaicoType.string)        # e.g. human.pedestrian.adult
    attribute: MosaicoType.list_(MosaicoType.string)       # e.g. pedestrian.moving ("" if none)
    x: MosaicoType.list_(MosaicoType.float32)
    y: MosaicoType.list_(MosaicoType.float32)
    z: MosaicoType.list_(MosaicoType.float32)
    width: MosaicoType.list_(MosaicoType.float32)
    length: MosaicoType.list_(MosaicoType.float32)
    height: MosaicoType.list_(MosaicoType.float32)
    yaw: MosaicoType.list_(MosaicoType.float32)            # rad, in the map frame
    vx: MosaicoType.list_(MosaicoType.float32)             # m/s, map frame
    vy: MosaicoType.list_(MosaicoType.float32)
    num_lidar_pts: MosaicoType.list_(MosaicoType.int32)


# --------------------------------------------------------------- point 1
class VehicleMonitorV2(Serializable, HeaderMixin):
    """Full vehicle state on a uniform grid (default 100 Hz), from scripts/1_vehicle_state/build_vehicle_state.py.

    SI units. Main speed from the pose (CAN 50 Hz); wheels, pedals, steering and IMU realigned
    with the chosen policy (topic metadata). brake_bar/throttle are calibrated on vehicle_monitor.
    """
    speed_mps: MosaicoType.float32
    speed_wheels_mps: MosaicoType.float32
    wheel_fl_mps: MosaicoType.float32
    wheel_fr_mps: MosaicoType.float32
    wheel_rl_mps: MosaicoType.float32
    wheel_rr_mps: MosaicoType.float32
    accel_x: MosaicoType.float32          # m/s^2, < 0 = deceleration
    accel_y: MosaicoType.float32
    yaw_rate: MosaicoType.float32         # rad/s
    steer_rad: MosaicoType.float32
    brake_raw: MosaicoType.float32        # pedal sensor 0-1, averaged over the grid period
    brake_bar: MosaicoType.float32        # calibrated
    brake_hold: MosaicoType.bool          # pressure without pedal with the car stopped (automatic hold)
    throttle_raw: MosaicoType.float32
    throttle: MosaicoType.float32         # calibrated on the vehicle_monitor scale (0-1000)
    slip_ratio: MosaicoType.float32       # (v_wheels - v_pose) / max(|v_pose|, 1 m/s)
    wheel_spread: MosaicoType.float32     # (max - min) wheels / v_wheels
    slip: MosaicoType.bool                # suspected slip, above threshold for at least slip_min_ms
    age_pose_ms: MosaicoType.float32      # age of the last source sample <= t
    age_wheels_ms: MosaicoType.float32
    age_pedals_ms: MosaicoType.float32


# --------------------------------------------------------------- point 2
class BrakeEvent(Serializable, HeaderMixin):
    """A braking event (timestamp = start) with the candidate cause inferred from map and annotations.

    It is a heuristic: cause_main says what was ahead, not why the driver braked.
    """
    duration_s: MosaicoType.float32
    end_offset_ns: MosaicoType.int64          # end of braking = timestamp + end_offset_ns
    peak_decel: MosaicoType.float32           # m/s^2 (negative)
    v_start: MosaicoType.float32              # m/s
    v_min: MosaicoType.float32
    stopped: MosaicoType.bool
    brake_max_bar: MosaicoType.float32
    used_pedal: MosaicoType.bool              # False = engine / regenerative braking only
    cause_main: MosaicoType.string            # pedone (pedestrian), veicolo (vehicle), ostacolo (obstacle), strisce (crosswalk), stop, curva (curve), nessuna (none)
    confidence: MosaicoType.float32           # 0 for "nessuna", 0.5-1 depending on distance
    has_pedestrian: MosaicoType.bool
    has_vehicle: MosaicoType.bool
    has_crosswalk: MosaicoType.bool
    has_stop_line: MosaicoType.bool
    has_obstacle: MosaicoType.bool            # cones / barriers on the path
    vehicle_merging: MosaicoType.bool         # the vehicle enters our path further ahead (turn)
    has_curve: MosaicoType.bool
    curve_deg: MosaicoType.float32            # how much the path turns in the 20 m ahead
    stop_line_type: MosaicoType.string        # TRAFFIC_LIGHT, STOP_SIGN, PED_CROSSING, ... or ""
    dist_pedestrian_m: Optional[MosaicoType.float32] = MosaicoField(default=None, nullable=True)
    dist_vehicle_m: Optional[MosaicoType.float32] = MosaicoField(default=None, nullable=True)
    closing_speed_mps: Optional[MosaicoType.float32] = MosaicoField(default=None, nullable=True)
    dist_crosswalk_m: Optional[MosaicoType.float32] = MosaicoField(default=None, nullable=True)
    dist_stop_line_m: Optional[MosaicoType.float32] = MosaicoField(default=None, nullable=True)
    dist_obstacle_m: Optional[MosaicoType.float32] = MosaicoField(default=None, nullable=True)


# --------------------------------------------------------------- point 3
class PedCrossingEvent(Serializable, HeaderMixin):
    """A pedestrian (annotated 3D position) inside a ped_crossing polygon on the path ahead of the car.

    timestamp = first keyframe with the pedestrian on the crosswalk. Reaction quantities come from
    vehicle_state (100 Hz); the entry instant has the resolution of the annotations (0.5 s).
    """
    ped_token: MosaicoType.string
    crossing_token: MosaicoType.string
    ped_moving: MosaicoType.bool              # pedestrian.moving attribute at first entry
    dist_to_crossing_m: MosaicoType.float32   # from bumper to crosswalk edge, along the path
    v_at_entry: MosaicoType.float32           # m/s
    already_stopped: MosaicoType.bool         # the car was already stopped when the pedestrian entered
    braked: MosaicoType.bool
    v_min: MosaicoType.float32
    delta_v: MosaicoType.float32
    peak_decel: MosaicoType.float32
    stopped: MosaicoType.bool
    reaction_time_s: Optional[MosaicoType.float32] = MosaicoField(default=None, nullable=True)
    stop_dist_m: Optional[MosaicoType.float32] = MosaicoField(default=None, nullable=True)
