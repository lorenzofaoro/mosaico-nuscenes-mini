"""Tipi custom per i segnali CAN di nuScenes che non hanno un equivalente nell'ontologia Mosaico."""
from typing import Optional

from mosaicolabs import HeaderMixin, MosaicoField, MosaicoType, Serializable


class VehicleMonitor(Serializable, HeaderMixin):
    """CAN 'vehicle_monitor' (nominale 2 Hz, con buchi fino a 1 s)."""
    brake: MosaicoType.float32            # pressione freno in bar, 0-126
    brake_switch: MosaicoType.int32       # 1 non premuto, 2 premuto, 3 confermato
    throttle: MosaicoType.float32         # 0-1000
    steering: MosaicoType.float32         # gradi al volante
    vehicle_speed: MosaicoType.float32    # km/h
    yaw_rate: MosaicoType.float32         # gradi/s
    left_signal: Optional[MosaicoType.int32] = MosaicoField(default=None, nullable=True)
    right_signal: Optional[MosaicoType.int32] = MosaicoField(default=None, nullable=True)


class SteerAngle(Serializable, HeaderMixin):
    """CAN 'steeranglefeedback' (100 Hz): angolo di sterzo in radianti, >0 a sinistra."""
    value: MosaicoType.float32


class PedestriansNearby(Serializable, HeaderMixin):
    """Riassunto delle annotazioni ufficiali per keyframe (2 Hz): niente YOLO, è ground truth."""
    count: MosaicoType.int32
    min_distance_m: MosaicoType.float32


# --------------------------------------------------------------- aggiunti al punto 0
class WheelSpeeds(Serializable, HeaderMixin):
    """CAN 'zoe_veh_info' (100 Hz): velocità delle 4 ruote in giri/min, più accelerazioni.

    La conversione in m/s (raggio ruota) si calibra sulla pose nel punto 1, non qui:
    in ingestion salviamo il dato grezzo.
    """
    fl_rpm: MosaicoType.float32
    fr_rpm: MosaicoType.float32
    rl_rpm: MosaicoType.float32
    rr_rpm: MosaicoType.float32
    longitudinal_accel: MosaicoType.float32   # m/s^2
    transversal_accel: MosaicoType.float32    # m/s^2
    odom_speed: MosaicoType.float32           # km/h, risoluzione grossolana
    steer_corrected: MosaicoType.float32      # gradi


class PedalSensors(Serializable, HeaderMixin):
    """CAN 'zoesensors' (~930 Hz): sensori grezzi 0-1 di freno e acceleratore.

    brake_sensor a riposo ~0,185, massimo ~0,42. steering_sensor è costante: non lo salviamo.
    """
    brake_sensor: MosaicoType.float32
    throttle_sensor: MosaicoType.float32


class AnnotatedObjects(Serializable, HeaderMixin):
    """Tutte le annotazioni 3D di un keyframe (2 Hz), come liste parallele (stile Lidar).

    Coordinate globali della mappa (frame 'map'), le stesse dei poligoni del map expansion.
    L'elemento i di ogni lista descrive l'oggetto i. Velocità come nel devkit
    (differenza tra annotazione precedente e successiva della stessa istanza), NaN se assente.
    """
    count: MosaicoType.int32
    instance_token: MosaicoType.list_(MosaicoType.string)
    category: MosaicoType.list_(MosaicoType.string)        # es. human.pedestrian.adult
    attribute: MosaicoType.list_(MosaicoType.string)       # es. pedestrian.moving ("" se nessuno)
    x: MosaicoType.list_(MosaicoType.float32)
    y: MosaicoType.list_(MosaicoType.float32)
    z: MosaicoType.list_(MosaicoType.float32)
    width: MosaicoType.list_(MosaicoType.float32)
    length: MosaicoType.list_(MosaicoType.float32)
    height: MosaicoType.list_(MosaicoType.float32)
    yaw: MosaicoType.list_(MosaicoType.float32)            # rad, nel frame mappa
    vx: MosaicoType.list_(MosaicoType.float32)             # m/s, frame mappa
    vy: MosaicoType.list_(MosaicoType.float32)
    num_lidar_pts: MosaicoType.list_(MosaicoType.int32)


# --------------------------------------------------------------- punto 1
class VehicleMonitorV2(Serializable, HeaderMixin):
    """Stato completo del veicolo su griglia uniforme (default 100 Hz), da scripts/1_vehicle_state/build_vehicle_state.py.

    Unità SI. Velocità principale dalla pose (CAN 50 Hz); ruote, pedali, sterzo e IMU riallineati
    con la politica scelta (metadati del topic). brake_bar/throttle sono calibrati su vehicle_monitor.
    """
    speed_mps: MosaicoType.float32
    speed_wheels_mps: MosaicoType.float32
    wheel_fl_mps: MosaicoType.float32
    wheel_fr_mps: MosaicoType.float32
    wheel_rl_mps: MosaicoType.float32
    wheel_rr_mps: MosaicoType.float32
    accel_x: MosaicoType.float32          # m/s^2, < 0 = decelerazione
    accel_y: MosaicoType.float32
    yaw_rate: MosaicoType.float32         # rad/s
    steer_rad: MosaicoType.float32
    brake_raw: MosaicoType.float32        # sensore pedale 0-1, media sul periodo della griglia
    brake_bar: MosaicoType.float32        # calibrato
    brake_hold: MosaicoType.bool          # pressione senza pedale ad auto ferma (mantenimento automatico)
    throttle_raw: MosaicoType.float32
    throttle: MosaicoType.float32         # calibrato sulla scala di vehicle_monitor (0-1000)
    slip_ratio: MosaicoType.float32       # (v_ruote - v_pose) / max(|v_pose|, 1 m/s)
    wheel_spread: MosaicoType.float32     # (max - min) ruote / v_ruote
    slip: MosaicoType.bool                # slittamento sospetto, oltre soglia per almeno slip_min_ms
    age_pose_ms: MosaicoType.float32      # età dell'ultimo campione sorgente <= t
    age_wheels_ms: MosaicoType.float32
    age_pedals_ms: MosaicoType.float32


# --------------------------------------------------------------- punto 2
class BrakeEvent(Serializable, HeaderMixin):
    """Una frenata (timestamp = inizio) con la causa candidata dedotta da mappa e annotazioni.

    È un'euristica: cause_main dice cosa c'era davanti, non perché il conducente ha frenato.
    """
    duration_s: MosaicoType.float32
    end_offset_ns: MosaicoType.int64          # fine frenata = timestamp + end_offset_ns
    peak_decel: MosaicoType.float32           # m/s^2 (negativo)
    v_start: MosaicoType.float32              # m/s
    v_min: MosaicoType.float32
    stopped: MosaicoType.bool
    brake_max_bar: MosaicoType.float32
    used_pedal: MosaicoType.bool              # False = solo freno motore / rigenerativo
    cause_main: MosaicoType.string            # pedone, veicolo, ostacolo, strisce, stop, curva, nessuna
    confidence: MosaicoType.float32           # 0 per "nessuna", 0,5-1 secondo la distanza
    has_pedestrian: MosaicoType.bool
    has_vehicle: MosaicoType.bool
    has_crosswalk: MosaicoType.bool
    has_stop_line: MosaicoType.bool
    has_obstacle: MosaicoType.bool            # coni / barriere sul percorso
    vehicle_merging: MosaicoType.bool         # il veicolo entra nel nostro percorso più avanti (svolta)
    has_curve: MosaicoType.bool
    curve_deg: MosaicoType.float32            # di quanto gira il percorso nei 20 m davanti
    stop_line_type: MosaicoType.string        # TRAFFIC_LIGHT, STOP_SIGN, PED_CROSSING, ... o ""
    dist_pedestrian_m: Optional[MosaicoType.float32] = MosaicoField(default=None, nullable=True)
    dist_vehicle_m: Optional[MosaicoType.float32] = MosaicoField(default=None, nullable=True)
    closing_speed_mps: Optional[MosaicoType.float32] = MosaicoField(default=None, nullable=True)
    dist_crosswalk_m: Optional[MosaicoType.float32] = MosaicoField(default=None, nullable=True)
    dist_stop_line_m: Optional[MosaicoType.float32] = MosaicoField(default=None, nullable=True)
    dist_obstacle_m: Optional[MosaicoType.float32] = MosaicoField(default=None, nullable=True)


# --------------------------------------------------------------- punto 3
class PedCrossingEvent(Serializable, HeaderMixin):
    """Un pedone (posizione 3D annotata) dentro un poligono ped_crossing sul percorso davanti all'auto.

    timestamp = primo keyframe con il pedone sulle strisce. Le grandezze di reazione vengono da
    vehicle_state (100 Hz); l'istante di ingresso ha la risoluzione delle annotazioni (0,5 s).
    """
    ped_token: MosaicoType.string
    crossing_token: MosaicoType.string
    ped_moving: MosaicoType.bool              # attributo pedestrian.moving al primo ingresso
    dist_to_crossing_m: MosaicoType.float32   # dal paraurti al bordo delle strisce, lungo il percorso
    v_at_entry: MosaicoType.float32           # m/s
    already_stopped: MosaicoType.bool         # l'auto era già ferma quando il pedone è entrato
    braked: MosaicoType.bool
    v_min: MosaicoType.float32
    delta_v: MosaicoType.float32
    peak_decel: MosaicoType.float32
    stopped: MosaicoType.bool
    reaction_time_s: Optional[MosaicoType.float32] = MosaicoField(default=None, nullable=True)
    stop_dist_m: Optional[MosaicoType.float32] = MosaicoField(default=None, nullable=True)
