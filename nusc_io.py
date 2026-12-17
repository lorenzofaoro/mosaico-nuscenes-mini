"""Lettura di nuScenes (v1.0-mini) e dell'espansione CAN bus senza nuscenes-devkit.

Il devkit non serve: le tabelle sono JSON e i dati sono file binari semplici.
Evitarlo elimina anche i conflitti di versione con numpy 2 richiesto da mosaicolabs.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CAMERAS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
RADARS = ["RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT",
          "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT"]
LIDAR = "LIDAR_TOP"
# Messaggi CAN usati (nome file -> frequenza nominale dal README del devkit)
CAN_MESSAGES = {"ms_imu": 100, "pose": 50, "steeranglefeedback": 100,
                "vehicle_monitor": 2, "zoe_veh_info": 100, "zoesensors": 1000}


@dataclass
class SensorRecord:
    token: str
    channel: str
    timestamp_us: int      # istante di acquisizione (orologio comune del veicolo)
    filename: str          # relativo alla radice del dataset
    is_key_frame: bool     # True = keyframe a 2 Hz, quello annotato e "sincronizzato"
    sample_token: str
    ego_pose_token: str


class NuScenesMini:
    def __init__(self, root: str | Path, version: str = "v1.0-mini"):
        self.root = Path(root).expanduser()
        meta = self.root / version
        if not meta.is_dir():
            raise FileNotFoundError(f"Non trovo {meta}: controlla --root")
        t = lambda name: json.loads((meta / f"{name}.json").read_text())
        self.scene = t("scene")
        self.sample = {r["token"]: r for r in t("sample")}
        self.ego_pose = {r["token"]: r for r in t("ego_pose")}
        self.calib = {r["token"]: r for r in t("calibrated_sensor")}
        self.sensor = {r["token"]: r for r in t("sensor")}
        self.log = {r["token"]: r for r in t("log")}
        self.instance = {r["token"]: r for r in t("instance")}
        self.category = {r["token"]: r for r in t("category")}
        self.sample_data = t("sample_data")
        self.annotations = t("sample_annotation")
        self.version = version

        self._channel_of_calib = {
            tok: self.sensor[c["sensor_token"]]["channel"] for tok, c in self.calib.items()}
        # sample_token -> scene_token
        self._scene_of_sample = {tok: s["scene_token"] for tok, s in self.sample.items()}
        self._ann_by_sample = defaultdict(list)
        for a in self.annotations:
            self._ann_by_sample[a["sample_token"]].append(a)

    # ------------------------------------------------------------------ scene
    def scene_names(self) -> list[str]:
        return [s["name"] for s in self.scene]

    def scene_by_name(self, name: str) -> dict:
        for s in self.scene:
            if s["name"] == name:
                return s
        raise KeyError(name)

    def scene_metadata(self, name: str) -> dict:
        s = self.scene_by_name(name)
        log = self.log[s["log_token"]]
        desc = s["description"]
        words = [w.strip().lower() for w in desc.split(",") if w.strip()]
        # ora locale dal nome del log: n015-2018-07-24-11-22-45+0800 -> 11
        hour = int(log["logfile"].split("-")[4])
        return {"dataset": "nuscenes", "version": self.version, "scene": name,
                "description": desc, "location": log["location"],
                "city": "boston" if log["location"].startswith("boston") else "singapore",
                "date_captured": log["date_captured"], "vehicle": log["vehicle"],
                "hour_local": hour, "nbr_samples": s["nbr_samples"],
                # tag per le query del punto 4 (QuerySequence().with_user_metadata(...))
                "is_night": "night" in words,
                "is_rain": any("rain" in w for w in words),
                "has_peds": any("ped" in w for w in words),
                "has_crosswalk": any("crosswalk" in w for w in words),
                "has_intersection": any("intersection" in w for w in words),
                "keywords": ";".join(words)}

    def sensor_records(self, name: str) -> dict[str, list[SensorRecord]]:
        """Tutti i sample_data (keyframe e sweep) della scena, per canale, in ordine di tempo."""
        scene_tok = self.scene_by_name(name)["token"]
        out: dict[str, list[SensorRecord]] = defaultdict(list)
        for r in self.sample_data:
            if self._scene_of_sample.get(r["sample_token"]) != scene_tok:
                continue
            ch = self._channel_of_calib[r["calibrated_sensor_token"]]
            out[ch].append(SensorRecord(r["token"], ch, r["timestamp"], r["filename"],
                                        r["is_key_frame"], r["sample_token"],
                                        r["ego_pose_token"]))
        for ch in out:
            out[ch].sort(key=lambda x: x.timestamp_us)
        return dict(out)

    def keyframes(self, name: str) -> list[dict]:
        """Keyframe ufficiali (2 Hz): per ognuno, il timestamp scelto da nuScenes per ogni canale."""
        recs = self.sensor_records(name)
        by_sample = defaultdict(dict)
        for ch, lst in recs.items():
            for r in lst:
                if r.is_key_frame:
                    by_sample[r.sample_token][ch] = r.timestamp_us
        samples = sorted((self.sample[t] for t in by_sample), key=lambda s: s["timestamp"])
        return [{"sample_token": s["token"], "timestamp_us": s["timestamp"],
                 **by_sample[s["token"]]} for s in samples]

    def ego_pose_of(self, rec: SensorRecord) -> dict:
        return self.ego_pose[rec.ego_pose_token]

    # ------------------------------------------------------------ annotazioni
    def pedestrians_per_keyframe(self, name: str, ego_channel: str = LIDAR) -> list[dict]:
        """Per ogni keyframe: numero di pedoni annotati e distanza minima dall'ego (m)."""
        out = []
        for rec in self.sensor_records(name)[ego_channel]:
            if not rec.is_key_frame:
                continue
            ego = np.array(self.ego_pose[rec.ego_pose_token]["translation"][:2])
            dists = []
            for a in self._ann_by_sample[rec.sample_token]:
                cat = self.category[self.instance[a["instance_token"]]["category_token"]]["name"]
                if cat.startswith("human.pedestrian"):
                    dists.append(float(np.linalg.norm(np.array(a["translation"][:2]) - ego)))
            out.append({"timestamp_us": rec.timestamp_us, "count": len(dists),
                        "min_distance_m": min(dists) if dists else 999.0})
        return out

    def objects_per_keyframe(self, name: str, ego_channel: str = LIDAR) -> list[dict]:
        """Per ogni keyframe: tutte le annotazioni 3D (frame mappa), con categoria, attributo e velocità."""
        if not hasattr(self, "_ann_by_token"):
            self._ann_by_token = {a["token"]: a for a in self.annotations}
            attr = json.loads((self.root / self.version / "attribute.json").read_text())
            self._attr_name = {a["token"]: a["name"] for a in attr}
        out = []
        for rec in self.sensor_records(name)[ego_channel]:
            if not rec.is_key_frame:
                continue
            objs = []
            for a in self._ann_by_sample[rec.sample_token]:
                inst = self.instance[a["instance_token"]]
                w, x, y, z = a["rotation"]
                yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
                vx, vy = self._velocity(a)
                objs.append({
                    "instance_token": a["instance_token"],
                    "category": self.category[inst["category_token"]]["name"],
                    "attribute": ";".join(self._attr_name[t] for t in a["attribute_tokens"]),
                    "x": a["translation"][0], "y": a["translation"][1], "z": a["translation"][2],
                    "width": a["size"][0], "length": a["size"][1], "height": a["size"][2],
                    "yaw": yaw, "vx": vx, "vy": vy, "num_lidar_pts": a["num_lidar_pts"]})
            out.append({"timestamp_us": rec.timestamp_us, "objects": objs})
        return out

    def _velocity(self, a: dict, max_dt: float = 1.5) -> tuple[float, float]:
        """Come box_velocity del devkit: (successiva - precedente) / dt, solo nel piano xy."""
        prev = self._ann_by_token.get(a["prev"]) or a
        nxt = self._ann_by_token.get(a["next"]) or a
        if prev is nxt:
            return float("nan"), float("nan")
        t0 = self.sample[prev["sample_token"]]["timestamp"] / 1e6
        t1 = self.sample[nxt["sample_token"]]["timestamp"] / 1e6
        dt = t1 - t0
        if dt <= 0 or dt > max_dt * (2 if prev is not a and nxt is not a else 1):
            return float("nan"), float("nan")
        return ((nxt["translation"][0] - prev["translation"][0]) / dt,
                (nxt["translation"][1] - prev["translation"][1]) / dt)

    # -------------------------------------------------------------- file dati
    def read_bytes(self, rec: SensorRecord) -> bytes:
        return (self.root / rec.filename).read_bytes()

    def read_lidar(self, rec: SensorRecord) -> np.ndarray:
        """LIDAR_TOP .pcd.bin: float32 x, y, z, intensity, ring (N x 5)."""
        return np.fromfile(self.root / rec.filename, dtype=np.float32).reshape(-1, 5)

    def read_radar(self, rec: SensorRecord) -> dict[str, np.ndarray]:
        """Radar .pcd binario (PCD v0.7): restituisce un dict campo -> array."""
        raw = (self.root / rec.filename).read_bytes()
        end = raw.index(b"DATA binary\n") + len(b"DATA binary\n")
        header = {}
        for line in raw[:end].decode("ascii").splitlines():
            parts = line.split()
            if parts:
                header[parts[0]] = parts[1:]
        fields, sizes, types = header["FIELDS"], header["SIZE"], header["TYPE"]
        kind = {"F": "f", "I": "i", "U": "u"}
        dtype = np.dtype([(f, f"<{kind[t]}{s}") for f, s, t in zip(fields, sizes, types)])
        n = int(header["POINTS"][0])
        arr = np.frombuffer(raw[end:end + n * dtype.itemsize], dtype=dtype)
        return {f: arr[f] for f in fields}

    # ------------------------------------------------------------------ CAN
    def can(self, name: str, message: str, can_root: str | Path | None = None) -> list[dict]:
        """Messaggi CAN della scena (es. 'ms_imu', 'pose', 'vehicle_monitor').

        Il file è scene-XXXX_<message>.json. utime è in microsecondi, stesso orologio dei sensori.
        """
        base = Path(can_root).expanduser() if can_root else self.root / "can_bus"
        f = base / f"{name}_{message}.json"
        if not f.exists():
            raise FileNotFoundError(f"{f} mancante: hai estratto can_bus.zip dentro --root?")
        data = json.loads(f.read_text())
        data.sort(key=lambda m: m["utime"])
        return data
