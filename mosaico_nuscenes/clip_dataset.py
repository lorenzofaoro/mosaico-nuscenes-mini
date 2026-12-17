"""Point 5: reader for the clips exported by scripts/5_clips/export_clips.py, ready for training.

Works without PyTorch; if torch is installed, ClipDataset is also a torch.utils.data.Dataset.
Each item is a clip (5 s): a dictionary with
  state    T x F array (aligned vehicle_state) and the column names
  images   list of T images (PIL) or None
  lidar    list of T N x 4 arrays or None
  labels   DataFrame of the objects (ego frame) per instant
  event    the event that generated the clip

  python -m mosaico_nuscenes.clip_dataset out/clips/frenate_tutte
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .brake_lib import CAUSE_EN

try:
    from torch.utils.data import Dataset as _Base
except ImportError:            # no torch: plain base class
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
    print(f"{len(ds)} clips in {ds.root}")
    print(ds.index.to_string(index=False))
    if len(ds):
        x = ds[0]
        print(f"\nfirst clip {x['clip']}: state {x['state'].shape} ({', '.join(x['state_cols'])}), "
              f"{sum(im is not None for im in x['images'])} images, "
              f"{sum(p is not None for p in x['lidar'])} LiDAR clouds, {len(x['labels'])} labels, "
              f"event cause: {CAUSE_EN.get(x['event']['event'].get('cause_main'), '-')}")
