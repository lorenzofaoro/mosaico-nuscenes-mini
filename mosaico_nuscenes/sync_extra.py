"""Extra synchronization policies for mosaicolabs.ml.SyncTransformer.

The three policies of SDK 0.9.0 (SyncHold, SyncAsOf, SyncDrop) only look at the past:
at each grid instant they take the last sample <= t. For recorded data
(offline training) we can also look into the future. It is enough to implement the
SyncPolicy protocol, i.e. a method apply(grid, s_ts, s_val) -> object array with None where missing.

Note: SyncTransformer carries only the last past sample from one chunk to the next.
These policies see the "next" sample only if it is in the same chunk, so use them with
long windows (to_pandas_chunks(window_sec=...) >= scene duration) or accept
a few None values at chunk borders.
"""
import numpy as np


class SyncNearest:
    """Closest sample in time (before or after), within tolerance_ns."""

    def __init__(self, tolerance_ns: int):
        self._tol = tolerance_ns

    def apply(self, grid, s_ts, s_val):
        out = np.full(len(grid), None, dtype=object)
        if len(s_ts) == 0:
            return out
        right = np.clip(np.searchsorted(s_ts, grid, side="left"), 0, len(s_ts) - 1)
        left = np.clip(right - 1, 0, len(s_ts) - 1)
        pick = np.where(np.abs(s_ts[left] - grid) <= np.abs(s_ts[right] - grid), left, right)
        ok = np.abs(s_ts[pick] - grid) <= self._tol
        out[ok] = s_val[pick[ok]]
        return out


class SyncLinear:
    """Linear interpolation between the sample before and the sample after.

    Scalar numeric values only. If the two samples are more than max_gap_ns apart
    (silent sensor, lost message) the point stays None instead of inventing data.
    """

    def __init__(self, max_gap_ns: int):
        self._max_gap = max_gap_ns

    def apply(self, grid, s_ts, s_val):
        out = np.full(len(grid), None, dtype=object)
        if len(s_ts) == 0:
            return out
        v = np.asarray(s_val, dtype=float)
        right = np.searchsorted(s_ts, grid, side="left")
        inside = (right > 0) & (right < len(s_ts))
        exact = (right < len(s_ts)) & (s_ts[np.clip(right, 0, len(s_ts) - 1)] == grid)
        out[exact] = v[right[exact]]
        r = right[inside & ~exact]
        idx = np.where(inside & ~exact)[0]
        t0, t1 = s_ts[r - 1], s_ts[r]
        ok = (t1 - t0) <= self._max_gap
        w = (grid[idx] - t0) / np.maximum(t1 - t0, 1)
        out[idx[ok]] = (v[r - 1] + w * (v[r] - v[r - 1]))[ok]
        return out
