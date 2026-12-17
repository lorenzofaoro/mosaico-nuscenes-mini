"""Punto 5: lettore delle clip esportate da scripts/5_clips/export_clips.py, pronto per un training.

Funziona senza PyTorch; se torch è installato, ClipDataset è anche un torch.utils.data.Dataset.
Ogni elemento è una clip (5 s): un dizionario con
  state    array T x F (vehicle_state allineato) e i nomi delle colonne
  images   lista di T immagini (PIL) o None
  lidar    lista di T array N x 4 o None
  labels   DataFrame degli oggetti (frame ego) per istante
  event    l'evento che ha generato la clip

  python -m mosaico_nuscenes.clip_dataset out/clips/frenate_tutte
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from torch.utils.data import Dataset as _Base
except ImportError:            # niente torch: classe base semplice
    _Base = object

STATE_COLS = ["speed_mps", "accel_x", "accel_y", "yaw_rate", "steer_rad", "brake_bar", "throttle"]


class ClipDataset(_Base):
    def __init__(self, root, load_images=True, load_lidar=True):
        self.root = Path(root)
        self.index = pd.read_parquet(self.root / "index.parquet")
        self.load_images, self.load_lidar = load_images, load_lidar

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        d = self.root / self.index["clip"].iloc[i]
        st = pd.read_parquet(d / "state.parquet")
        item = {"clip": d.name, "t_rel_s": st.t_rel_s.to_numpy(np.float32),
                "state": st[STATE_COLS].to_numpy(np.float32), "state_cols": STATE_COLS,
                "labels": pd.read_parquet(d / "labels.parquet"),
                "event": json.loads((d / "event.json").read_text())}
        if self.load_images:
            from PIL import Image
            item["images"] = [Image.open(d / f) if isinstance(f, str) else None for f in st.cam_file]
        if self.load_lidar:
            item["lidar"] = [np.load(d / f) if isinstance(f, str) else None for f in st.lidar_file]
        return item


if __name__ == "__main__":
    ds = ClipDataset(sys.argv[1] if len(sys.argv) > 1 else "out/clips/frenate_tutte")
    print(f"{len(ds)} clip in {ds.root}")
    print(ds.index.to_string(index=False))
    if len(ds):
        x = ds[0]
        print(f"\nprima clip {x['clip']}: stato {x['state'].shape} ({', '.join(x['state_cols'])}), "
              f"{sum(im is not None for im in x['images'])} immagini, "
              f"{sum(p is not None for p in x['lidar'])} nuvole LiDAR, {len(x['labels'])} etichette, "
              f"causa evento: {x['event']['event'].get('cause_main', '-')}")
