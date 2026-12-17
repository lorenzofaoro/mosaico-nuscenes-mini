#!/usr/bin/env bash
# Downloads nuScenes mini (4.2 GB) and the CAN bus expansion (0.8 GB) into ~/data/nuscenes.
# First register at https://www.nuscenes.org/nuscenes#download and accept the terms
# (CC BY-NC-SA 4.0 license, non-commercial use only). The links below are the public S3 mirror.
set -euo pipefail
DEST="${1:-$HOME/data/nuscenes}"
BASE="https://motional-nuscenes.s3.amazonaws.com/public/v1.0"
mkdir -p "$DEST" && cd "$DEST"
wget -c "$BASE/v1.0-mini.tgz"
wget -c "$BASE/can_bus.zip"
tar xzf v1.0-mini.tgz                       # creates maps/ samples/ sweeps/ v1.0-mini/
# from the CAN bus archive, extract only the 10 mini scenes
unzip -o -q can_bus.zip $(for s in 0061 0103 0553 0655 0757 0796 0916 1077 1094 1100; do echo "can_bus/scene-${s}_*"; done)
# vector map (crosswalks, stop lines, traffic lights...): ~400 MB, needed from point 0 onwards
wget -c "$BASE/nuScenes-map-expansion-v1.3.zip"
unzip -o -q nuScenes-map-expansion-v1.3.zip -d maps   # creates maps/expansion/*.json
du -sh samples sweeps v1.0-mini can_bus maps/expansion
echo "Done. You can delete v1.0-mini.tgz, can_bus.zip and nuScenes-map-expansion-v1.3.zip."
