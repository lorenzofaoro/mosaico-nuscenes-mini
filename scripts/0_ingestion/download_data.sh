#!/usr/bin/env bash
# Scarica nuScenes mini (4,2 GB) e l'espansione CAN bus (0,8 GB) in ~/data/nuscenes.
# Prima registrati su https://www.nuscenes.org/nuscenes#download e accetta i termini
# (licenza CC BY-NC-SA 4.0, solo uso non commerciale). I link sotto sono il mirror S3 pubblico.
set -euo pipefail
DEST="${1:-$HOME/data/nuscenes}"
BASE="https://motional-nuscenes.s3.amazonaws.com/public/v1.0"
mkdir -p "$DEST" && cd "$DEST"
wget -c "$BASE/v1.0-mini.tgz"
wget -c "$BASE/can_bus.zip"
tar xzf v1.0-mini.tgz                       # crea maps/ samples/ sweeps/ v1.0-mini/
# dal CAN bus estraggo solo le 10 scene di mini
unzip -o -q can_bus.zip $(for s in 0061 0103 0553 0655 0757 0796 0916 1077 1094 1100; do echo "can_bus/scene-${s}_*"; done)
# mappa vettoriale (strisce, stop line, semafori...): ~400 MB, serve dal punto 0 in poi
wget -c "$BASE/nuScenes-map-expansion-v1.3.zip"
unzip -o -q nuScenes-map-expansion-v1.3.zip -d maps   # crea maps/expansion/*.json
du -sh samples sweeps v1.0-mini can_bus maps/expansion
echo "Fatto. Puoi cancellare v1.0-mini.tgz, can_bus.zip e nuScenes-map-expansion-v1.3.zip."
