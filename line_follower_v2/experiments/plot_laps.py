"""Wheel speed against position on the track, one line per lap (light = first lap, dark = last).

    .venv/bin/python plot_laps.py <recording.npz> <out.png> [--case 0] [--title "..."]

Uses the actual wheel speeds (`wheel` in the recording; older recordings: the actions). For a car with
inertia it adds two more panels: the dv it asked for, per wheel.
"""
import argparse
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sim import TRACKS  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("npz")
p.add_argument("out")
p.add_argument("--case", type=int, default=0)
p.add_argument("--title", default="")
a = p.parse_args()

z = np.load(a.npz)
i = a.case
cfg = json.loads(str(z["cfg"]))
track = str(z["track"])
wp = np.load(TRACKS / f"{track}_waypoints.npy")
if z["direction"][i] == 1:
    wp = wp[::-1]
cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(wp, axis=0), axis=1))])
L = cum[-1]
pos = z["pos"][:-1, i]
s = cum[np.array([np.linalg.norm(wp - q, axis=1).argmin() for q in pos])]
inertia = bool(cfg.get("accel"))
speed = z["wheel"][1:, i] if "wheel" in z.files else z["act"][:, i] * 3      # speed it drove with this step
dv = z["act"][:, i] * cfg.get("accel", 0) * 0.05 if inertia else None         # dv per step it asked for
parts = np.split(np.arange(len(s)), np.flatnonzero(np.diff(s) < -L / 2) + 1)
lo, hi = wp.min(0), wp.max(0)
corners = sorted(cum[np.linalg.norm(wp - np.array(v), axis=1).argmin()] for v in
                 [(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])]) if "square" in track else []

INK, MUTED, GRID = "#1f2430", "#6b7280", "#e5e7eb"
panels = [("left wheel\nspeed", speed[:, 0], 3.3), ("right wheel\nspeed", speed[:, 1], 3.3)]
if inertia:
    m = cfg["accel"] * 0.05 * 1.1
    panels += [("left wheel\n$\\Delta v$ asked", dv[:, 0], m), ("right wheel\n$\\Delta v$ asked", dv[:, 1], m)]
fig, axes = plt.subplots(len(panels), 1, figsize=(11, 3.3 * len(panels)), sharex=True, dpi=160)
n = len(parts)
cols = plt.cm.Blues(np.linspace(0.35, 0.95, n))
for ax, (name, y, lim) in zip(axes, panels):
    for c in corners:
        ax.axvline(c, color=GRID, lw=8, zorder=0)
    for k, idx in enumerate(parts):
        if len(idx) < 3:
            continue
        ax.plot(s[idx], y[idx], color=cols[k], lw=1.6,
                label=f"lap {k + 1}" + (" (from the start)" if k == 0 else "") + (" (unfinished)" if k == n - 1 else ""))
    ax.set_ylim(-lim, lim)
    ax.axhline(0, color=GRID, lw=1)
    ax.set_ylabel(name, color=INK)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=MUTED)
fig.suptitle(a.title, x=0.07, ha="left", color=INK, fontsize=13, fontweight="bold")
axes[-1].set_xlabel("position along the track (px), 0 to one lap", color=INK)
axes[-1].set_xlim(0, L)
for k, c in enumerate(corners):
    axes[0].text(c, 3.35, f"corner {k + 1}", ha="center", va="bottom", color=MUTED, fontsize=8)
axes[-1].legend(loc="lower left", fontsize=8, frameon=False, ncol=3)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(a.out)
print(a.out, n, "laps;", int(z["reward"][:, i].sum()), "coins")
