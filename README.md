# MOSAICO on nuScenes mini: multi-rate sensor alignment and event mining

I wanted to test how [Mosaico](https://github.com/mosaico-labs/mosaico), an open-source data
platform for robotics and Physical AI, works on a real autonomous-driving dataset. This repository
takes the 10 scenes of **nuScenes mini**, puts every sensor into Mosaico with its own clock, and then
uses Mosaico's features end to end: custom data types, server-side queries, time synchronization,
derived data written back as topics, and export of ML-ready clips.

```mermaid
flowchart LR
    A["nuScenes mini<br/>10 scenes · 7 kinds of data<br/>rates from 2 Hz to ~1 kHz"] --> B["Mosaico<br/>one typed archive<br/>native timestamps"]
    B --> C["vehicle state<br/>100 Hz, fused from 6 CAN streams"]
    C --> D["events<br/>braking · pedestrians on crosswalks"]
    D --> E["scenario queries<br/>answered in milliseconds"]
    E --> F["ML clips<br/>5 s, aligned, ready to train"]
```

> Everything in this README was run on a local Mosaico server (`mosaicod` 0.9.0, Python SDK
> `mosaicolabs` 0.9.0). Every script can also run directly on the raw files, and in every case the
> server gave **exactly the same numbers** as the files.

**Contents:**
[Why](#why) ·
[Key results](#key-results) ·
[Filling the gaps between samples](#filling-the-gaps-between-samples) ·
[Architecture](#architecture) ·
[Requirements](#requirements) ·
[Usage](#usage) ·
[Repository structure](#repository-structure) ·
[Limitations and lessons learned](#limitations-and-lessons-learned) ·
[License and credits](#license-and-credits)

---

## Why

### The data of a self-driving car is many streams, not one

A test vehicle records dozens of streams at the same time. Each one has its own format, its own
rate and its own clock, and nobody lines them up for you. nuScenes is a good example:

| Stream | Format | Rate |
|---|---|---|
| 6 cameras | JPEG images | ~12 Hz |
| LiDAR | 3D point cloud | 20 Hz |
| 5 radars | point clouds with velocity | ~13 Hz |
| CAN bus (6 messages used) | scalar signals: pedals, wheels, steering, IMU | 2 Hz to ~1 kHz |
| Ego pose | 6-DoF pose in the map | 50 Hz |
| 3D annotations | boxes with class, attribute, velocity | 2 Hz (keyframes) |
| HD map | vector polygons: crosswalks, stop lines, sidewalks, lanes | static |

The plot below shows **one second** of one scene. Each tick is one measurement. No two sensors
share a timestamp, and some, like the brake pressure in `vehicle_monitor`, give only 2 values per
second.

![One second of scene-0061: each tick is a measurement](examples/timeline_scene-0061.png)

### The useful answers sit between the streams

Almost no interesting question can be answered from a single sensor. Take *"did the driver brake
because a pedestrian was on the crosswalk?"*. To answer it you need five sources, in five formats,
at five rates, on the same timeline:

```mermaid
flowchart LR
    P["brake pedal<br/>~1 kHz, raw counts"] --> Q{{"did the driver brake<br/>for a pedestrian<br/>on the crosswalk?"}}
    S["speed and acceleration<br/>50-100 Hz"] --> Q
    O["pedestrian 3D box<br/>2 Hz"] --> Q
    M["crosswalk polygon<br/>static map"] --> Q
    C["front camera<br/>~12 Hz"] --> Q
```

This is the daily work of an autonomous-driving data team: find the moments that matter (hard
braking, near misses, rare scenarios), understand why they happened, and turn them into training
and test sets. With raw log files it means:

- a parser for every format, and often a different one for every vehicle;
- timestamp joins written by hand, with silent choices about what to do between two samples;
- a full scan of every log for every new question;
- results saved as loose CSV files that nobody else can query.

On ten 20-second scenes that is annoying. On a fleet that records hours per vehicle per day, it
does not scale.

### What Mosaico brings

| Problem | What Mosaico offers | Where this repo uses it |
|---|---|---|
| Heterogeneous formats | One typed archive. A new message type (ontology) is a small Python class | CAN signals, 3D annotations, braking and crosswalk events |
| Different rates | Native timestamps are kept. Nothing is resampled at ingestion | All 165 topics |
| Finding the moments that matter | Queries run on the server, on sequence metadata and on message values, plus `clusterize` / `intersect` to turn matches into time intervals | Night scenes, hard braking, pedestrians on crosswalks |
| Aligning for analysis and ML | Explicit, replaceable synchronization policies in the SDK | Vehicle state, ML clips |
| Reusing results | Derived data written back as topics, queryable like any sensor | `vehicle_state`, `events/brake`, `events/ped_crossing` |

This project checks each line of that table on real data, and measures what each choice costs.

### The same question, without and with Mosaico

Take one concrete question: *"show me every hard braking (deceleration below -2 m/s²) recorded in
Boston, with the front camera around it"*.

```mermaid
flowchart TB
    subgraph noMosaico["Without Mosaico: every question re-reads the logs"]
        direction LR
        W1["find Boston logs<br/>in the JSON tables"] --> W2["parse 6 CAN files<br/>per scene, 2 Hz to 1 kHz"]
        W2 --> W3["align them by hand,<br/>rebuild brake pressure"]
        W3 --> W4["scan the whole signal<br/>for decel < -2 m/s²"]
        W4 --> W5["look up camera frames<br/>by timestamp"]
    end
    subgraph withMosaico["With Mosaico: derived once, then queried"]
        direction LR
        M1["one query:<br/>city == boston AND<br/>peak_decel < -2"] --> M2["2 events<br/>0103, 0655"]
        M2 --> M3["stream only<br/>those 5 s windows"]
    end
```

| | Without Mosaico (raw files) | With Mosaico |
|---|---|---|
| Code to write | parsers for JSON, CAN, images, plus timestamp joins | one `Query` built from the catalogue |
| Data read per question | every CAN file of every candidate scene, end to end | only the matching events, then only their time windows |
| Next question ("same, but at night") | the same scan again, or a cache you build and maintain yourself | change one metadata filter |
| Where the result lives | a local CSV | a typed topic that the next query can use |
| Measured here | (not timed: on mini it is seconds, on a fleet it grows with the size of the logs) | **1-11 ms** per query on the server |

The work does not disappear: fusing the CAN streams and detecting braking (points 1 and 2) still
has to be done once. The difference is that it is done **once**, written back as data, and every
later question is a query instead of a new pass over all the logs. On 10 short scenes the gain is
small. On thousands of hours of fleet data it is the difference between minutes of scanning and an
instant answer.

### What Mosaico is not

Mosaico is a platform for **recorded data**: archiving, searching, aligning and exporting logs after
the drive, in the data-development loop of a team. It does not run on board the vehicle and is not
a real-time middleware. The causal policies (`SyncHold`, `SyncAsOf`) let you reproduce what a
system *would have known* at each instant, but the processing itself happens offline.

---

## Key results

| # | Goal | Result |
|---|---|---|
| 0 | Ingest every sensor with queryable scene metadata | 10 scenes, **165 topics**, all read back identical to the files. Metadata queries in a few ms |
| 1 | A single vehicle state at 100 Hz from 6 CAN streams | **19,649 messages**. Brake pressure rebuilt from the pedal, R² 0.95 / 0.73 |
| 1b | How to fill the gaps between samples ([section](#filling-the-gaps-between-samples)) | With a 2 Hz sensor, *hold* sees braking **255 ms late**. Linear interpolation is **15x more accurate** offline |
| 2 | Braking events with a candidate cause | **7 events**: pedestrian 2, vehicle 3, obstacle 1, crosswalk 1. 2 of them are regenerative (no pedal) |
| 3 | Pedestrians on crosswalks and driver reaction | **14 cases**, 3 with the car moving. Minimum speed **6 km/h** with a pedestrian vs **29 km/h** without |
| 4 | Catalogue of server-side scenario queries | **14 named queries**, each answered in **1-11 ms** |
| 5 | ML-ready clips from any query | **7 clips** of 5 s on a 10 Hz grid, ~7 MB each without LiDAR, ~32 MB with |

### 0. Ingestion and scene metadata

Each scene becomes one Mosaico **sequence**. Each sensor becomes one **topic** inside it, with its
original timestamps (16-21 topics per scene, 165 in total). `scripts/0_ingestion/verify_ingest.py` reads every topic back
and checks message counts and rates against the files: all 165 pass.

Mosaico has built-in types for images, point clouds and poses, but not for nuScenes-specific data.
Three custom types were added in `ontology_nuscenes.py`, each a few lines of Python:

| Topic | Custom type | Content | Rate |
|---|---|---|---|
| `can/wheels` | `WheelSpeeds` | rpm of the 4 wheels | 100 Hz |
| `can/pedals` | `PedalSensors` | raw brake and throttle pedal sensors | ~1 kHz |
| `ann/objects` | `AnnotatedObjects` | all 3D boxes of a keyframe as parallel lists | 2 Hz |

Every sequence also gets **metadata** that the server can filter on:

| Key | Example | Derived from |
|---|---|---|
| `city` | `boston`, `singapore` | log location |
| `hour_local` | `17` | log name, converted to local time |
| `is_night`, `is_rain` | `true` | scene description |
| `has_peds`, `has_crosswalk`, `has_intersection` | `true` | annotations and HD map |

| Server query | Matching scenes |
|---|---|
| `is_night == true` | 1077, 1094, 1100 |
| `is_rain == true` | 1094 |
| `city == "boston"` | 0103, 0553, 0655, 0757 |
| `hour_local > 17` | 3 scenes |

### 1. Vehicle state at 100 Hz

The six CAN messages arrive at six different rates. They are fused into one `vehicle_state` topic
at 100 Hz with speed, longitudinal and lateral acceleration, yaw rate, steering, brake pressure,
throttle, wheel speed and wheel slip.

```mermaid
flowchart LR
    VM["vehicle_monitor<br/>2 Hz · brake in whole bar"] -->|calibration target| BR[brake_bar]
    PD["zoesensors<br/>~1 kHz · raw pedal"] -->|"box average + linear fit"| BR
    PO["pose<br/>50 Hz"] -->|linear| SP[speed, accel_x]
    IMU["ms_imu<br/>100 Hz"] --> YR[yaw_rate, accel_y]
    ST["steeranglefeedback<br/>100 Hz"] --> STR[steering]
    WH["zoe_veh_info<br/>100 Hz · wheel rpm"] --> WS[wheel speed, slip]
    BR & SP & YR & STR & WS --> VS[("vehicle_state<br/>100 Hz topic")]
```

- **Brake pressure from the pedal.** The CAN bus reports brake pressure only at 2 Hz and in whole
  bar, and it trails the pedal by about half a second. The pedal sensor runs at ~1 kHz. A linear
  fit maps pedal to pressure, separately for each car, because Boston and Singapore use two
  different vehicles: **R² 0.95** (Boston) and **0.73** (Singapore).
- **An unexpected brake hold.** On the Boston car the pressure stays high with the pedal released
  and the car stopped. It is an automatic hold. Those samples are left out of the fit and flagged
  in a `brake_hold` field.
- **No wheel slip** in any of the 10 scenes, once false positives below 3 m/s are removed.

On the hardest braking of the dataset the gain is easy to see: the 2 Hz signal starts late and
moves in steps, while the 100 Hz state follows the pedal.

![Brake and speed in scene-0103: original 2 Hz signal vs 100 Hz vehicle_state](examples/frenata_scene-0103.png)

How each 100 Hz value is filled in from slower sensors depends on the synchronization policy.
`vehicle_state` uses linear interpolation by default (`--policy` changes it). The choice and its
cost are covered in their own section:
[Filling the gaps between samples](#filling-the-gaps-between-samples).

### 2. Braking events with a candidate cause

A braking event is an interval where `accel_x < -1 m/s²` **or** `brake_bar > 3` while the car moves
faster than 1 m/s. The *or* matters: the car is an electric Renault Zoe, and some of its braking is
regenerative, with no pedal at all.

The **server** finds the intervals with a value query on `vehicle_state` followed by `clusterize`.
Only then does the client download the data, and only inside those intervals. A candidate cause is
assigned by checking, in this order, what lies along the path the car actually drove in the next
seconds:

```mermaid
flowchart TD
    E([braking event]) --> P{"pedestrian on the path,<br/>not on a sidewalk?"}
    P -->|yes| PED[pedestrian]
    P -->|no| V{"moving vehicle ahead,<br/>closing in or under 2 s,<br/>or merging into the path?"}
    V -->|yes| VEH[vehicle]
    V -->|no| O{"cones or barriers<br/>on the path?"}
    O -->|yes| OBS[obstacle]
    O -->|no| X{"crosswalk<br/>within 20 m?"}
    X -->|yes| CRO[crosswalk]
    X -->|no| S{"stop line<br/>on the path?"}
    S -->|yes| STO[stop line]
    S -->|no| C{"path turns<br/>more than 30°?"}
    C -->|yes| CUR[curve]
    C -->|no| NO[no evident cause]
```

Each event is written back to Mosaico as a typed `BrakeEvent` message in `events/brake`: interval,
speed profile, peak deceleration, pedal use, the main cause, a confidence score and the distance to
every candidate. From then on it can be queried like any sensor.

![Hardest braking (scene-0103) seen from above: future path, nearby objects and the vehicle merging in](examples/frenata_0103_vista_alto.png)

![The same braking: front camera at the start of braking and 2.5 s later, top view, and vehicle_state at 100 Hz (labels in Italian)](examples/frenata_scene-0103_camera.png)

*Front camera at the start of the braking and 2.5 s later, top view with the future path, and the
100 Hz vehicle state. The car on the left merges into the lane while the ego car brakes from 32 to
6 km/h.*

| Scene | Time | Speed | Peak decel. | Pedal | Candidate cause |
|---|---|---|---|---|---|
| 0061 | 1.2 s | 30 → 27 km/h | -1.00 m/s² | yes | pedestrian |
| 0061 | 11.8 s | 15 → 8 km/h | -1.07 m/s² | yes | vehicle |
| 0061 | 18.3 s | 8 → 7 km/h | -1.11 m/s² | yes | obstacle (cones) |
| 0103 | 4.3 s | 32 → 6 km/h | -2.85 m/s² | yes | vehicle merging in |
| 0655 | 9.3 s | 31 → 22 km/h | -2.19 m/s² | **no** | crosswalk |
| 0757 | 6.7 s | 7 → 1 km/h | -1.39 m/s² | **no** | vehicle |
| 0916 | 5.2 s | 16 → 14 km/h | -0.95 m/s² | yes | pedestrian |

Two events have no pedal at all. They are regenerative braking, and you only find them by combining
acceleration (from the pose) with the pedal sensor (from the CAN bus). A detector based on the brake
pedal alone would miss them.

### 3. Pedestrians on crosswalks

A pedestrian counts as "on the crosswalk" when its annotated 3D position falls inside a crosswalk
polygon of the HD map, ahead of the car along its future path. For each case the driver's reaction
is measured from `vehicle_state`: when braking started, how much speed was lost, whether the car
stopped, and how far from the crosswalk.

![scene-0553: crosswalks (blue), stop lines, traffic lights and pedestrians on the crosswalk (red)](examples/mappa_scene-0553.png)

```mermaid
flowchart LR
    A["ann/objects<br/>pedestrian boxes, 2 Hz"] --> I{"inside a crosswalk<br/>polygon on the<br/>car's path?"}
    M["HD map<br/>crosswalk polygons"] --> I
    I -->|yes| R["driver reaction<br/>from vehicle_state"]
    R --> W[("events/ped_crossing<br/>PedCrossingEvent")]
```

- **14 cases** on 4 crosswalks. In 11 of them the car was already stopped.
- **3 cases with the car moving.** In scene-0061 the crosswalk was 38 m away and the driver was
  already braking. In scene-1094 (night, rain) two pedestrians crossed together, and the car went on
  at 9 km/h, slowing to 6 km/h without using the brake.
- **Control group:** 9 crosswalks passed with nobody on them. Median minimum speed **29 km/h**,
  against **6 km/h** with a pedestrian.

![Speed around the moment a pedestrian enters the crosswalk](examples/reazione_strisce_offline.png)

### 4. Server-side scenario queries

Once raw sensors, vehicle state and events are all in Mosaico, a driving scenario is just a query.
`query_catalog.py` defines 14 named queries that combine **sequence metadata** (which scenes) with
**message values** (which moments):

```mermaid
sequenceDiagram
    participant C as client script
    participant M as mosaicod
    C->>M: query: is_night == true AND events/brake.cause == "pedestrian"
    M-->>C: matching sequences and topics
    C->>M: clusterize(gap = 300 ms)
    M-->>C: time intervals
    C->>M: get_data_streamer(start, end)
    M-->>C: only the messages inside those intervals
```

| Query | Combines | Result on mini |
|---|---|---|
| `scene_notte` (night scenes) | metadata | 3 scenes |
| `scene_pioggia` (rain) | metadata | 1 scene |
| `frenate_tutte` (all braking) | events | 7 events |
| `frenate_notte` (braking at night) | metadata + events | 0 |
| `frenate_pioggia` (braking in rain) | metadata + events | 0 |
| `frenate_boston_forti` (hard braking in Boston) | metadata + events | 2 (0103, 0655) |
| `frenate_rigenerative` (no pedal) | events | 2 (0655, 0757) |
| `frenate_per_pedone` (cause: pedestrian) | events | 2 (0061, 0916) |
| `frenate_veicolo_si_immette` (vehicle merging) | events | 1 (0103) |
| `frenate_senza_causa` (no evident cause) | events | 0 |
| `pedoni_strisce_auto_in_moto` (pedestrian, car moving) | events | 3 |
| `pedoni_strisce_notte` (pedestrian at night) | metadata + events | 6 (all in 1094) |
| `slittamento_in_frenata` (wheel slip while braking) | vehicle state | 0 |
| `pedale_premuto_in_moto` (brake > 5 bar, moving) | vehicle state | 2 intervals |

Every query answers in **1-11 ms**. An empty result is a real answer too: in the night and rain
scenes of mini there is no braking at all.

### 5. ML-ready clips

Any query from the catalogue can be turned into a dataset. Each event becomes a 5 s clip (2.5 s
before and after) on a common 10 Hz grid anchored to the LiDAR sweeps. Each stream is aligned with
the policy that fits it, and the choice is written in the clip's manifest:

```mermaid
flowchart LR
    Q[catalogue query] --> EV[events]
    EV --> G["10 Hz grid<br/>± 2.5 s around the event"]
    LID["LiDAR 20 Hz"] -->|"one sweep every two"| G
    CAM["CAM_FRONT ~12 Hz"] -->|"nearest frame, offset in ms"| G
    VS["vehicle_state 100 Hz"] -->|"SyncLinear, max gap 200 ms"| G
    ANN["annotations 2 Hz"] -->|"interpolated per object,<br/>in the ego frame"| G
    G --> CL[("clip folder")]
```

The plots below show the same scene before and after: native samples on the left, the same sensors
on the 10 Hz grid on the right.

| Native rates | On the 10 Hz grid |
|---|---|
| ![Native samples, scene-1100](examples/timeline_scene-1100_nativa.png) | ![Same sensors on a 10 Hz grid, scene-1100](examples/timeline_scene-1100_10hz.png) |

Output layout:

```
out/clips/frenate_tutte/
├── index.parquet              one row per clip: scene, cause, city, night, rain, ...
└── scene-0103_04.3s/
    ├── state.parquet          51 rows: time, camera/LiDAR file, vehicle state, sample age
    ├── labels.parquet         3D boxes in the ego frame (x forward, y left), per instant
    ├── cam/000.jpg ...        CAM_FRONT frame per instant
    ├── lidar/000.npy ...      N x 4 float32 point cloud per instant (optional)
    ├── event.json             the event that generated the clip
    └── manifest.json          query, grid, sync policies, scene metadata, license
```

The 7 braking clips take 52 MB without LiDAR and 226 MB with it. `mosaico_nuscenes/clip_dataset.py` reads them as a
dataset (a PyTorch `Dataset` if PyTorch is installed, a plain Python class otherwise).

---

## Filling the gaps between samples

Every alignment asks the same question. The analysis wants a value at instant *t*, but the sensor
measured at *t0* and *t1*, never at *t*. What goes in the gap? Mosaico does not decide for you: it
stores the native samples, and the SDK's `SyncTransformer` fills each grid instant with an explicit
**synchronization policy**. The choice changes the numbers, so this project measured it.

### The five policies

```
sensor samples   ●─────────────────────●─────────────────────●
                 t0 (v0)               t1 (v1)               t2
grid instant                  ▲ t

SyncHold        v0, the last sample before t, however old it is
SyncAsOf(τ)     v0 if t - t0 ≤ τ, otherwise empty
SyncDrop(T)     v0 only if t0 falls in the grid cell (t - T, t], otherwise empty
SyncNearest     whichever of v0 and v1 is closer in time: it can come from the future
SyncLinear      v0 + (v1 - v0) · (t - t0) / (t1 - t0), empty if t1 - t0 exceeds a max gap
```

| Policy | Where it comes from | Looks at | Leaves gaps empty? | Use it when |
|---|---|---|---|---|
| `SyncHold` | SDK 0.9.0 | past | no, never | you must reproduce what a system knew at that moment (real time, replay) and a stale value is better than none |
| `SyncAsOf(τ)` | SDK 0.9.0 | past | yes, if the last sample is older than τ | as Hold, but a value that is too old must count as missing |
| `SyncDrop(T)` | SDK 0.9.0 | past | yes, if no sample falls in the grid cell | you only want values actually measured in that cell, for example to count events |
| `SyncNearest(τ)` | this repo, `sync_extra.py` | past and future | yes, beyond τ | offline, for things that cannot be averaged: camera frames, LiDAR sweeps, labels |
| `SyncLinear(max gap)` | this repo, `sync_extra.py` | past and future | yes, beyond the max gap | offline, for continuous numeric signals: speed, acceleration, pressure |

The three SDK policies are causal: they never use a sample from after *t*. That is right on board,
but on recorded data it throws away information you already have. `SyncNearest` and `SyncLinear`
fill that hole. Each one is a class with a single `apply(grid, timestamps, values)` method, and
`SyncTransformer` accepts it with no other change.

### Experiment 1: how much does each policy cost?

`scripts/1_vehicle_state/compare_sync_policies.py` takes fast signals as the truth (speed from the 50 Hz pose, brake pedal
from the ~1 kHz sensor), downsamples them to 2, 5, 10 and 20 Hz as if the sensor were slow, rebuilds
them with each policy on the original instants and measures the error on all 10 scenes.

![Error of each synchronization policy vs sensor rate](examples/politiche_confronto.png)

Speed RMSE while braking (m/s), and how late the start of a braking is detected:

| Sensor rate | Hold / AsOf | Nearest | Linear | Onset delay, Hold | Onset delay, Linear |
|---|---|---|---|---|---|
| 2 Hz | 0.297 | 0.165 | **0.020** | 255 ms late | 50 ms early |
| 5 Hz | 0.125 | 0.071 | **0.006** | 105 ms late | 8 ms early |
| 10 Hz | 0.059 | 0.035 | **0.003** | 55 ms late | 8 ms early |
| 20 Hz | 0.026 | 0.019 | **0.001** | 30 ms late | 2 ms early |

- With a 2 Hz sensor, Hold is **about 15 times less accurate** than Linear while braking, and it
  sees the braking a quarter of a second late. That delay is half the sampling period, on average.
- Hold and AsOf give the same numbers here because AsOf's tolerance was larger than the sensor
  period. They only differ when a sensor goes silent.
- Linear sees the onset slightly *early*: it draws a straight line towards a sample from the future.
  That is fine offline, and it is exactly why it must never be used on board.
- Linear leaves 1-2% of the instants empty, where the gap was longer than its max gap. It prefers no
  value to an invented one.

### Experiment 2: filled grid or honest gaps?

`scripts/0_ingestion/alignment_experiments.py` puts all the sensors of scene-0103 on a 10 Hz grid and counts, for each policy, how
many grid instants stay empty and how old the value used is:

| 10 Hz grid, scene-0103 | Hold | AsOf (150 ms) | Drop (100 ms) |
|---|---|---|---|
| `CAM_FRONT` (~12 Hz): empty instants | 0% | 4% | 7% |
| `CAM_FRONT`: mean age of the value | 44 ms | 24 ms | 21 ms |
| `vehicle_monitor` (2 Hz): empty instants | 2% | 62% | 81% |
| `vehicle_monitor`: mean age of the value | 226 ms | 63 ms | 13 ms |

Hold fills almost everything, but a 2 Hz signal on a 10 Hz grid is then mostly repeated values up to
half a second old. AsOf and Drop return fresher values and say clearly where nothing was measured.
Neither is wrong: the right answer depends on whether the next step can handle missing values.

A third check (experiment C) uses nuScenes' own camera-to-keyframe pairing as a reference. The past-only
policies pick the same CAM_FRONT frame as nuScenes in 100% of the keyframes of scene-0103, Nearest
in 90%.

### What this repo uses, and why

| Data | Policy | Why |
|---|---|---|
| `vehicle_state` (point 1) | `SyncLinear` (default), selectable with `--policy` | offline analysis of continuous signals: the most accurate |
| Brake pressure (point 1) | box average of the ~1 kHz pedal, then calibration | the 2 Hz pressure is too slow and too coarse to interpolate |
| Clip camera (point 5) | nearest frame, offset stored in ms | an image cannot be interpolated |
| Clip vehicle state (point 5) | `SyncLinear`, max gap 200 ms, sample age stored | accurate, and gaps stay visible |
| Clip labels (point 5) | per-object linear interpolation in the ego frame | 2 Hz boxes on a 10 Hz grid |
| Event timeline plot (`event_timeline.py`) | `SyncHold`, colour = age of the value | shows how stale a held value gets |

The lesson: **there is no default policy**. Each stream needs one that matches its type and the use
of the result, and the choice should be written next to the data. That is why every clip's
`manifest.json` records the policy used for each stream.

---

## Architecture

```mermaid
flowchart LR
    subgraph raw["nuScenes mini (files on disk)"]
        J["JSON tables<br/>annotations, poses"]
        S["cameras, LiDAR, radar"]
        C["CAN bus expansion"]
        M["map expansion"]
    end
    subgraph srv["Mosaico server: mosaicod + PostgreSQL"]
        B["nuscenes_mini_scene-XXXX<br/>raw topics + metadata"]
        D["..._vehicle_state<br/>..._brake_events<br/>..._ped_crossing_events"]
    end
    subgraph cli["Python client: mosaicolabs SDK + this repo"]
        I["ingestion<br/>custom ontology"]
        V["vehicle state<br/>sync + calibration"]
        E["event mining<br/>rules + HD map"]
        X["clip export<br/>sync policies"]
    end
    J & S & C --> I --> B
    B --> V --> D
    D --> E --> D
    M --> E
    B & D -->|"server-side queries<br/>metadata, values, clusterize"| X
    X --> P[("ML clips<br/>parquet, jpg, npy")]
```

**Who does what.** `mosaicod` (written in Rust) stores the data and runs the queries, with
PostgreSQL holding the metadata. The Python SDK writes and reads data, and does the time
synchronization on the client side. This repository adds the nuScenes readers, the custom types,
the analysis and the export.

### Data model in Mosaico

```
nuscenes_mini_scene-0103                      raw data, never modified
│   metadata: city=boston, hour_local=…, is_night=false, is_rain=false, has_peds=true, …
├── CAM_FRONT … CAM_BACK_RIGHT                Image, ~12 Hz
├── LIDAR_TOP                                 point cloud, 20 Hz
├── RADAR_FRONT …                             point cloud, ~13 Hz
├── ego_pose                                  pose, 50 Hz
├── can/vehicle_monitor, can/pose, …          CAN, 2-100 Hz
├── can/wheels, can/pedals                    custom types, 100 Hz / ~1 kHz
└── ann/objects                               custom type, 2 Hz

nuscenes_mini_scene-0103__vehicle_state       derived, rebuilt with --replace
└── vehicle_state                             100 Hz
nuscenes_mini_scene-0103__brake_events
└── events/brake                              one BrakeEvent per braking
nuscenes_mini_scene-0103__ped_crossing_events
└── events/ped_crossing                       one PedCrossingEvent per pedestrian
```

### Design choices

- **Raw data is never modified.** One sequence per scene, native timestamps, nothing resampled.
- **Each derived product lives in its own sequence**, named `nuscenes_mini_<scene>__<product>`, with
  the scene metadata copied in so it can be filtered the same way. SDK 0.9.0 has no public method
  to delete a single topic, so this is what keeps every product rebuildable without touching the raw data.
- **Filter on the server, synchronize on the client.** Searches run on `mosaicod`, and only the
  matching time windows travel over the network.
- **Every step can also run from the files** (`--source offline` or `--offline`). Getting the same
  numbers both ways is the test that Mosaico stores and returns the data unchanged.

---

## Requirements

| Requirement | Version used |
|---|---|
| OS | Ubuntu 24.04 (any Linux with Docker should work) |
| Python | 3.12 |
| Docker | 29, with the compose plugin |
| Mosaico | `mosaicod` 0.9.0 and `mosaicolabs` 0.9.0 |
| Python packages | declared in [`pyproject.toml`](pyproject.toml): `mosaicolabs`, `numpy`, `pandas`, `pyarrow`, `matplotlib`, `pillow`, `shapely` |
| Disk | ~6 GB for the data, plus 1-2 GB for the Mosaico archive |
| Optional | PyTorch, only to use `ClipDataset` as a `torch.utils.data.Dataset` |

The nuScenes devkit is **not** needed: `nusc_io.py` and `nusc_map.py` read the tables, sensors,
CAN bus and map directly.

---

## Usage

### 1. Install

```bash
git clone https://github.com/lorenzofaoro/mosaico-nuscenes-mini.git
cd mosaico-nuscenes-mini
python3 -m venv .venv && source .venv/bin/activate
pip install -e .           # installs the mosaico_nuscenes library and its dependencies
```

### 2. Start the Mosaico server

`mosaicod` needs a PostgreSQL database for its metadata. [`compose.yaml`](compose.yaml) starts both,
with the official [`mosaicod` 0.9.0 image](https://github.com/mosaico-labs/mosaico/pkgs/container/mosaicod)
and the data kept in Docker volumes:

```bash
docker compose up -d        # PostgreSQL + mosaicod on 127.0.0.1:6726
docker compose ps           # both services should be "running"
```

The password in `compose.yaml` is for local use only: the server listens on `127.0.0.1` and is not
reachable from other machines. See the [`mosaicod` documentation](https://docs.mosaico.dev/daemon/)
for other configurations.

The scripts connect to `localhost:6726` by default; use `--host` and `--port` to change it.

### 3. Download the data

```bash
./scripts/0_ingestion/download_data.sh   # nuScenes mini + CAN bus expansion + map expansion -> ~/data/nuscenes
```

The data is not included in this repository. Register on [nuscenes.org](https://www.nuscenes.org)
and accept the [terms of use](https://www.nuscenes.org/terms-of-use) first. The script downloads the
three archives and keeps only the CAN files of the 10 mini scenes.

### 4. Run the pipeline

The points run in order, because each one builds on the previous ones:

```mermaid
flowchart LR
    P0["0 · ingestion"] --> P1["1 · vehicle state"]
    P1 --> P2["2 · braking events"]
    P1 --> P3["3 · crosswalks"]
    P2 & P3 --> P4["4 · query catalogue"]
    P4 --> P5["5 · ML clips"]
```

```bash
# Point 0: explore, ingest, verify
python scripts/0_ingestion/explore_rates.py  --root ~/data/nuscenes            # rates, jitter, gaps, timeline plot
python scripts/0_ingestion/check_map.py      --root ~/data/nuscenes            # map and annotations check, top view
python scripts/0_ingestion/ingest.py         --root ~/data/nuscenes --replace  # one sequence per scene
python scripts/0_ingestion/verify_ingest.py  --root ~/data/nuscenes            # read back, compare with the files
python scripts/0_ingestion/query_metadata.py                                   # night, rain, city, hour

# Point 1: vehicle state
python scripts/1_vehicle_state/build_vehicle_state.py   --root ~/data/nuscenes
python scripts/1_vehicle_state/compare_sync_policies.py --root ~/data/nuscenes # hold / as-of / nearest / linear
python scripts/1_vehicle_state/query_vehicle_state.py

# Point 2: braking events
python scripts/2_braking/find_braking_events.py --root ~/data/nuscenes
python scripts/2_braking/query_braking.py

# Point 3: pedestrians on crosswalks
python scripts/3_crosswalks/find_ped_crossings.py --root ~/data/nuscenes

# Point 4: query catalogue (all queries, or --only <name> ...)
python scripts/4_queries/run_query_catalog.py

# Point 5: clip export and reading
python scripts/5_clips/export_clips.py --query frenate_tutte --root ~/data/nuscenes --no-lidar
python -m mosaico_nuscenes.clip_dataset out/clips/frenate_tutte
```

Run everything from the repository root: outputs go to `out/`. Every script has `--help`. The ones marked "yes / no" in
[Repository structure](#repository-structure) also run without a server: add `--source offline`
(or `--offline`) and `--root ~/data/nuscenes`.

### 5. Use the clips in your own code

```python
from mosaico_nuscenes.clip_dataset import ClipDataset

ds = ClipDataset("out/clips/frenate_tutte", load_lidar=False)
clip = ds[0]

clip["state"]          # float32 array, 51 x 7
clip["state_cols"]     # speed_mps, accel_x, accel_y, yaw_rate, steer_rad, brake_bar, throttle
clip["t_rel_s"]        # time of each row relative to the event, -2.5 ... +2.5 s
clip["images"]         # 51 CAM_FRONT frames (PIL images)
clip["labels"]         # DataFrame of 3D boxes in the ego frame, per instant
clip["event"]          # the event that generated the clip (cause, speeds, ...)
```

---

## Repository structure

```
mosaico-nuscenes-mini/
├── README.md  LICENSE  compose.yaml  pyproject.toml  requirements.txt
├── mosaico_nuscenes/          the library: readers, ontology, sync policies, event logic (no server needed)
├── scripts/
│   ├── 0_ingestion/           download, exploration, ingestion into Mosaico, checks
│   ├── 1_vehicle_state/       100 Hz vehicle state and synchronization experiments
│   ├── 2_braking/             braking events with a candidate cause
│   ├── 3_crosswalks/          pedestrians on crosswalks and driver reaction
│   ├── 4_queries/             catalogue of server-side scenario queries
│   └── 5_clips/               export of ML-ready clips
├── examples/                  plots and CSV files shown in this README
└── docs/                      implementation plan and report (in Italian)
```

The folders under `scripts/` follow the points of [Key results](#key-results). Scripts import the
library as `mosaico_nuscenes`, so install it once with `pip install -e .` and run them from the
repository root.

| File | What it does | Needs the server |
|---|---|---|
| **Library** (`mosaico_nuscenes/`) | | |
| `nusc_io.py` | Reads the JSON tables, LiDAR, radar and CAN bus without the nuScenes devkit | no |
| `nusc_map.py` | Vector map (map expansion v1.3) with shapely: crosswalks, stop lines, sidewalks, "what is on the path ahead" | no |
| `nusc_messages.py` | Converts each sensor into Mosaico `Message`s, one topic per sensor | no |
| `ontology_nuscenes.py` | Custom types: CAN signals, `AnnotatedObjects`, `BrakeEvent`, `PedCrossingEvent` | no |
| `sources.py` | One data source for server or files, and writing of derived data | no |
| `sync_extra.py` | `SyncNearest` and `SyncLinear` policies for the SDK's `SyncTransformer` | no |
| `vehicle_state_lib.py` | Per-vehicle calibration and construction of the vehicle state | no |
| `brake_lib.py` | Braking intervals, future path, interpolated objects, cause rules | no |
| `query_catalog.py` | The 14 named scenario queries | no |
| `clip_dataset.py` | `ClipDataset` to read the exported clips | no |
| **Point 0: ingestion** (`scripts/0_ingestion/`) | | |
| `download_data.sh` | Downloads nuScenes mini, CAN bus and map expansion | no |
| `explore_rates.py` | Rates, jitter and gaps of every stream; timeline plot | no |
| `check_map.py` | Map and 3D annotations per scene, top view | no |
| `ingest.py` | One sequence per scene, with metadata | yes |
| `verify_ingest.py` | Reads every topic back and compares counts and rates with the files | yes |
| `query_metadata.py` | Metadata queries: night, rain, city, hour | yes |
| `visual_checks.py` | Camera frame and vehicle data for each metadata query | yes |
| `alignment_experiments.py` | First alignment experiments (A, B, C) | yes / no |
| **Point 1: vehicle state** (`scripts/1_vehicle_state/`) | | |
| `build_vehicle_state.py` | Writes the `vehicle_state` topic at 100 Hz | yes / no |
| `compare_sync_policies.py` | Compares Hold / AsOf / Nearest / Linear at 2-20 Hz | yes / no |
| `query_vehicle_state.py` | Queries on the vehicle state: brake, deceleration, slip | yes |
| `event_timeline.py` | Event timeline: native samples vs 10 Hz grid | no |
| **Point 2: braking** (`scripts/2_braking/`) | | |
| `find_braking_events.py` | Braking events, candidate cause, `events/brake` topic, plots | yes / no |
| `query_braking.py` | Queries on braking events | yes |
| **Point 3: crosswalks** (`scripts/3_crosswalks/`) | | |
| `find_ped_crossings.py` | Pedestrians on crosswalks and driver reaction, `events/ped_crossing` topic | yes / no |
| **Point 4: queries** (`scripts/4_queries/`) | | |
| `run_query_catalog.py` | Runs the query catalogue and prints scenes and intervals | yes / no |
| **Point 5: clips** (`scripts/5_clips/`) | | |
| `export_clips.py` | 5 s clips for any catalogue query | yes / no |

Code, comments and console output are in English. Two things stay in Italian because they are
part of the data: the query names of the catalogue and the cause values stored in `events/brake`
(*frenate* = braking events, *pedone* = pedestrian, *veicolo* = vehicle, *strisce* = crosswalk,
*notte* = night, *pioggia* = rain). The plots in `examples/` were generated before the translation
and still have Italian labels; running the scripts again produces them in English.

---

## Limitations and lessons learned

### About the analysis

- **The dataset is tiny.** nuScenes mini has 10 scenes of about 20 s: 7 braking events and 3
  pedestrian cases with the car moving. The numbers show that the pipeline works end to end. They
  say nothing general about how people drive.
- **Causes are heuristic, not causal.** The rules were tuned while looking at the same 7 events, so
  they are fitted to them and must be validated on the full nuScenes. The map has traffic lights but
  not their state, so a red light cannot be told from a green one.
- **Annotations are at 2 Hz.** Objects between keyframes are interpolated linearly, which is coarse
  for a pedestrian who changes direction.
- **Brake calibration is approximate**, especially on the Singapore car (R² 0.73).
- **Only one camera goes into the clips** (CAM_FRONT). The other five are in Mosaico, but are not
  exported yet.

### About Mosaico 0.9.0

What worked well:

- **Custom types are cheap.** A new message type is a small class, and the server queries its
  fields exactly like built-in ones.
- **Queries are fast.** Metadata and value filters plus `clusterize` answer in milliseconds, and
  only the matching windows are downloaded.
- **Synchronization is explicit.** Policies are named and replaceable, and a new one is a class with
  a single `apply` method.
- **Derived data is first-class.** Writing events back as topics makes them queryable together with
  the sensors, which is what makes the query catalogue possible.
- **The data comes back unchanged.** Every server result matched the offline result from the files.

What to watch out for (these are mostly design choices or SDK 0.9.0 details, not bugs):

| Issue | Workaround used here |
|---|---|
| The built-in sync policies (`SyncHold`, `SyncAsOf`, `SyncDrop`) only look at the past. `SyncPolicy` is a public protocol, so new policies can be plugged in | `SyncNearest` and `SyncLinear` in `sync_extra.py` |
| The server can delete a single topic (`topic_delete` action), but SDK 0.9.0 has no public client method for it (`MosaicoClient.topic_delete` is on the main branch, after 0.9.0) | Derived data in separate sequences, rebuilt with `--replace` |
| By design, sequence and topic metadata are immutable once written; `sequence_update` only adds new topics ([docs](https://github.com/mosaico-labs/mosaico/blob/main/docs/main/docs/learn/updating_sequences.mdx)) | Re-ingest with `--replace` when the metadata changes |
| Metadata keys cannot contain `/` | Flat keys such as `is_night`, `city` |
| Topic names come back with a leading `/` | `lstrip("/")` before matching |
| `with_name_match` without wildcards is an exact match | Patterns such as `nuscenes_mini_*__brake_events` |
| Reading an unknown type registers a dynamic class with that name | Import `ontology_nuscenes` before any read from the server |

### What I would do next

- Run the same pipeline on the full nuScenes (850 scenes) to validate the cause rules on events
  they were not tuned on.
- Replace the hand-written rules with a learned model trained on the exported clips.
- Add the other five cameras and the radars to the clips.

---

## License and credits

**Code:** MIT, see [`LICENSE`](LICENSE).

**Data:** [nuScenes](https://www.nuscenes.org) by Motional, released under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), for non-commercial use only.
The images in `examples/` are derived from nuScenes and are under the same license. No raw
nuScenes data is included in this repository.

**Mosaico:** [mosaico-labs/mosaico](https://github.com/mosaico-labs/mosaico) (server `mosaicod` and
Python SDK `mosaicolabs`), Apache License 2.0. Documentation at [docs.mosaico.dev](https://docs.mosaico.dev).
This is an independent test project, not an official Mosaico example.

If you use Mosaico, its authors ask to cite:

```bibtex
@software{MosaicoLabs,
  author  = {{Mosaico Team}},
  title   = {{Mosaico: The Open-Source Data Platform for Robotics and Physical AI.}},
  url     = {https://mosaico.dev},
  year    = {2025},
  note    = {Available from https://mosaico.dev/ and https://github.com/mosaico-labs/mosaico}
}
```

If you use nuScenes, please cite:

```bibtex
@inproceedings{caesar2020nuscenes,
  title     = {nuScenes: A multimodal dataset for autonomous driving},
  author    = {Caesar, Holger and Bankiti, Varun and Lang, Alex H. and Vora, Sourabh and
               Liong, Venice Erin and Xu, Qiang and Krishnan, Anush and Pan, Yu and
               Baldan, Giancarlo and Beijbom, Oscar},
  booktitle = {CVPR},
  year      = {2020}
}
```
