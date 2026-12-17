"""Politiche di sincronizzazione aggiuntive per mosaicolabs.ml.SyncTransformer.

Le tre politiche dell'SDK 0.9.0 (SyncHold, SyncAsOf, SyncDrop) guardano solo al passato:
a ogni istante della griglia prendono l'ultimo campione <= t. Per dati registrati
(training offline) si può guardare anche al futuro. Basta implementare il protocollo
SyncPolicy, cioè un metodo apply(grid, s_ts, s_val) -> array di oggetti con None dove manca.

Attenzione: SyncTransformer porta da un chunk al successivo solo l'ultimo campione passato.
Queste politiche vedono il campione "dopo" solo se è nello stesso chunk, quindi usale con
finestre lunghe (to_pandas_chunks(window_sec=...) >= durata della scena) o accetta
qualche None ai bordi dei chunk.
"""
import numpy as np


class SyncNearest:
    """Campione più vicino nel tempo (prima o dopo), entro tolerance_ns."""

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
    """Interpolazione lineare tra il campione prima e quello dopo.

    Solo per valori numerici scalari. Se i due campioni distano più di max_gap_ns
    (sensore muto, messaggio perso) il punto resta None invece di inventare dati.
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
