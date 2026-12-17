"""Punto 1, esperimento: quanto si perde ricostruendo un segnale lento con Hold, AsOf, Nearest o Linear?

Metodo (su tutte le scene):
  1. verità = segnale veloce: velocità dalla pose (50 Hz) e pedale del freno (zoesensors, mediato a 100 Hz);
  2. lo si sottocampiona a f = 2, 5, 10, 20 Hz, come se il sensore fosse lento;
  3. lo si ricostruisce sugli istanti originali con ogni politica e si misura l'errore:
     RMSE su tutta la scena, RMSE solo in frenata (decelerazione < --decel), ritardo nel rilevare
     l'inizio di una frenata (pedale oltre riposo + 0,05 per almeno 200 ms).
Produce out/politiche/confronto.csv, confronto.png e frenata_<scena>.png.

  python scripts/1_vehicle_state/compare_sync_policies.py --root ~/data/nuscenes                 # sorgenti da Mosaico
  python scripts/1_vehicle_state/compare_sync_policies.py --root ~/data/nuscenes --source offline
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mosaico_nuscenes.nusc_io import NuScenesMini
from mosaico_nuscenes import vehicle_state_lib as L

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--source", choices=["mosaico", "offline"], default="mosaico")
ap.add_argument("--freqs", type=float, nargs="*", default=[2, 5, 10, 20])
ap.add_argument("--decel", type=float, default=-1.0)
ap.add_argument("--plot-scene", default="scene-0103")
ap.add_argument("--out", default="out/politiche")
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=6726)
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
POLICIES = ["hold", "asof", "nearest", "linear"]

ds = NuScenesMini(args.root)
scenes = ds.scene_names()
if args.source == "mosaico":
    from mosaicolabs import MosaicoClient
    with MosaicoClient.connect(args.host, args.port) as client:
        sig = {s: L.load_mosaico(client, f"nuscenes_mini_{s}") for s in scenes}
else:
    sig = {s: L.load_offline(ds, s) for s in scenes}


def subsample(ts, v, f):
    """Simula un sensore a f Hz: prende il campione più vicino a un orologio uniforme."""
    clock = np.arange(ts[0], ts[-1], int(1e9 / f))
    idx = np.unique(np.clip(np.searchsorted(ts, clock), 0, len(ts) - 1))
    return ts[idx], v[idx]


def onsets(ts, v, thr, min_on_ns=200_000_000, min_off_ns=1_000_000_000):
    """Inizi di frenata "veri": sopra soglia per almeno 200 ms, dopo almeno 1 s sotto soglia."""
    above = v > thr
    out, last_off_start, i = [], ts[0] - min_off_ns, 0
    while i < len(v):
        if above[i]:
            j = i
            while j < len(v) and above[j]:
                j += 1
            if ts[min(j, len(v) - 1)] - ts[i] >= min_on_ns and ts[i] - last_off_start >= min_off_ns:
                out.append(ts[i])
            last_off_start = ts[min(j, len(v) - 1)]
            i = j
        else:
            i += 1
    return np.array(out, dtype=np.int64)


rows = []
for s in scenes:
    p, ped, vm = sig[s]["pose"], sig[s]["pedals"], sig[s]["vm"]
    # verità 1: velocità pose 50 Hz;  verità 2: pedale freno mediato su 10 ms e preso a 100 Hz
    t_v, v = p.ts, p.val["velocity.linear.x"]
    braking = p.val["acceleration.linear.x"] < args.decel
    sm = L.box_average(ped.ts, ped.val["brake_sensor"], 10_000_000)
    t_b = np.arange(ped.ts[0], ped.ts[-1], 10_000_000)
    b = np.interp(t_b, ped.ts, sm)
    rest = np.median(b)
    true_on = onsets(t_b, b, rest + 0.05)
    for f in args.freqs:
        sv_t, sv = subsample(t_v, v, f)
        sb_t, sb = subsample(t_b, b, f)
        for pol in POLICIES:
            rv = np.array([np.nan if x is None else x for x in L.make_policy(pol, f).apply(t_v, sv_t, sv)], float)
            rb = np.array([np.nan if x is None else x for x in L.make_policy(pol, f).apply(t_b, sb_t, sb)], float)
            ok_v, ok_b = ~np.isnan(rv), ~np.isnan(rb)
            err_v = rv - v
            row = {"scene": s, "f_hz": f, "policy": pol,
                   "speed_rmse_mps": np.sqrt(np.nanmean(err_v ** 2)),
                   "speed_rmse_braking_mps": np.sqrt(np.nanmean(err_v[braking] ** 2)) if braking.any() else np.nan,
                   "brake_rmse_raw": np.sqrt(np.nanmean((rb - b) ** 2)),
                   "coverage_%": 100 * min(ok_v.mean(), ok_b.mean()),
                   "n_brake_onsets": len(true_on)}
            # ritardo nel vedere l'inizio frenata: per ogni inizio vero, inizio ricostruito più vicino entro 1 s
            rec_on = onsets(t_b[ok_b], rb[ok_b], rest + 0.05)
            lags = []
            for t in true_on:
                cand = rec_on[(rec_on >= t - 1e9) & (rec_on <= t + 1e9)]
                if len(cand):
                    lags.append((cand[np.argmin(np.abs(cand - t))] - t) / 1e6)
            row["onset_lag_ms"] = np.mean(lags) if lags else np.nan
            rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(out / "confronto.csv", index=False)
summary = (df.groupby(["f_hz", "policy"])
             [["speed_rmse_mps", "speed_rmse_braking_mps", "brake_rmse_raw", "onset_lag_ms", "coverage_%"]]
             .mean().round(3).reset_index())
print("Media su tutte le scene (velocità in m/s, freno in unità grezze 0-1, ritardo in ms)\n")
print(summary.to_string(index=False))
summary.to_csv(out / "confronto_medie.csv", index=False)

# ---------------------------------------------------------------- grafici
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

colors = {"hold": "#d62728", "asof": "#ff7f0e", "nearest": "#2ca02c", "linear": "#1f77b4"}
fig, axs = plt.subplots(1, 3, figsize=(14, 4))
for ax, col, title in zip(axs, ["speed_rmse_mps", "speed_rmse_braking_mps", "onset_lag_ms"],
                          ["RMSE velocità (m/s)", "RMSE velocità in frenata (m/s)", "ritardo inizio frenata (ms)"]):
    for pol in POLICIES:
        d = summary[summary.policy == pol]
        ax.plot(d.f_hz, d[col], "o-", color=colors[pol], label=pol)
    ax.set_xscale("log")
    ax.set_xticks(args.freqs)
    ax.set_xticklabels([f"{f:g}" for f in args.freqs])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("frequenza del sensore simulato (Hz)")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
axs[0].legend(title="asof = hold se non ci sono buchi", title_fontsize=7)
fig.tight_layout()
fig.savefig(out / "confronto.png", dpi=110)

# una frenata reale: vehicle_monitor 2 Hz contro vehicle_state 100 Hz (Hold e Linear)
s = args.plot_scene
veh = ds.scene_metadata(s)["vehicle"]
cal = L.calibrate(sig, {x: ds.scene_metadata(x)["vehicle"] for x in scenes})[veh]
st = {"linear": L.build_state(sig[s], cal, hz=100, policy="linear")}
vm = sig[s]["vm"]
t0 = st["linear"].timestamp_ns.iloc[0]
i = int(np.argmax(st["linear"].brake_bar.to_numpy()))
tc = (st["linear"].timestamp_ns.iloc[i] - t0) / 1e9
fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
a1.step((vm.ts - t0) / 1e9, vm.val["brake"], where="post", color="gray", lw=2, label="vehicle_monitor 2 Hz (originale)")
for pol, d in st.items():
    a1.plot((d.timestamp_ns - t0) / 1e9, d.brake_bar, color=colors[pol], lw=1, label="vehicle_state 100 Hz (pedale ~1 kHz calibrato)")
a1.set_ylabel("freno (bar)")
a1.legend(fontsize=8)
a2.step((vm.ts - t0) / 1e9, vm.val["vehicle_speed"] / 3.6, where="post", color="gray", lw=2, label="vehicle_monitor 2 Hz")
a2.plot((st["linear"].timestamp_ns - t0) / 1e9, st["linear"].speed_mps, color=colors["linear"], label="pose 50 Hz -> 100 Hz linear")
a2.plot((st["linear"].timestamp_ns - t0) / 1e9, st["linear"].speed_wheels_mps, color="purple", lw=0.8, label="ruote 100 Hz")
a2.set_ylabel("velocità (m/s)")
a2.set_xlabel("tempo dall'inizio scena (s)")
a2.legend(fontsize=8)
a1.set_xlim(max(0, tc - 6), tc + 6)
fig.suptitle(f"{s}: frenata più forte", fontsize=10)
fig.tight_layout()
fig.savefig(out / f"frenata_{s}.png", dpi=110)
print(f"\nsalvati {out / 'confronto.png'} e {out / f'frenata_{s}.png'}")
