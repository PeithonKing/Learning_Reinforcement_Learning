"""All figures for the LF2 paper note. Reads runs/*/log.jsonl, runs/*/final.json, paper/data/cases.json.

    .venv/bin/python paper/figures.py        -> paper/fig/*.png, paper/data/figures.json (plotted numbers)
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
runs = here.parent / "runs"
fig_dir = here / "fig"
sys.path.insert(0, str(here.parent))

# validated default palette (dataviz skill), fixed order
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2, "legend.frameon": False,
})
plotted = {}


def log(name):
    return [json.loads(l) for l in (runs / name / "log.jsonl").read_text().splitlines()]


def seeds(group):
    return sorted([p.name for p in runs.glob(group + "_s*") if re.fullmatch(re.escape(group) + r"_s\d+", p.name)
                   and (p / "final.json").exists()], key=lambda n: int(n.rsplit("_s", 1)[1]))


def finals(group):
    return [json.loads((runs / n / "final.json").read_text())["final"]["success"] * 100 for n in seeds(group)]


def first95(name):
    return next((r["step"] for r in log(name) if r["success"] >= 0.95), None)


def save(fig, name):
    fig.savefig(fig_dir / name, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def curves(ax, group, color, label, thin=True):
    names = seeds(group)
    L = [log(n) for n in names]
    n = min(len(l) for l in L)
    x = np.array([r["step"] for r in L[0][:n]]) / 1000
    Y = np.array([[r["success"] * 100 for r in l[:n]] for l in L])
    if thin:
        for y in Y:
            ax.plot(x, y, color=color, lw=0.8, alpha=0.35)
    ax.plot(x, Y.mean(0), color=color, lw=2.2, label=f"{label} (mean of {len(names)})")
    plotted.setdefault("curves", {})[group] = {"k_steps": x.tolist(), "mean": Y.mean(0).round(1).tolist(),
                                               "seeds": Y.round(1).tolist()}
    return x, Y


def dots(ax, groups, labels, colors, y0=0):
    """One row per group: each seed a dot, mean a bar."""
    for k, (g, lab) in enumerate(zip(groups, labels)):
        v = finals(g) if isinstance(g, str) else g
        y = y0 + k
        ax.scatter(v, np.full(len(v), y) + np.linspace(-0.12, 0.12, len(v)), s=46, color=colors[k],
                   edgecolor=SURF, linewidth=1.5, zorder=3)
        m = np.mean(v)
        ax.plot([m, m], [y - 0.3, y + 0.3], color=INK, lw=2, zorder=4)
        ax.text(1.01, y, f"{m:.0f}%", va="center", color=INK, fontsize=10, fontweight="bold",
                transform=ax.get_yaxis_transform())
        plotted.setdefault("dots", {})[str(g) if isinstance(g, str) else lab] = [round(x, 1) for x in v]
    ax.set_yticks(range(y0, y0 + len(groups)), labels)
    ax.set_xlim(-4, 104)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    if not ax.yaxis_inverted():
        ax.invert_yaxis()
    ax.grid(axis="y", visible=False)


# 1. setup: tracks and the car -------------------------------------------------------------
def fig_setup():
    import sim
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1.6, 1.6, 1]})
    for a, t, n in zip(ax[:2], ["square_orig", "square"], ["Sharp square", "Split-colour square"]):
        s = sim.Sim(1, t, (5, 3, 40, 20))
        a.imshow(~s.img, cmap="gray", vmin=0, vmax=1)
        wp = s.wp[0]
        a.scatter(wp[::5, 0], wp[::5, 1], s=8, color=C[3], zorder=3)
        a.set_title(n)
        a.axis("off")
    a = ax[2]
    pts = sim.sensor_layout(5, 3, 40, 20)
    a.add_patch(plt.Rectangle((-50, -50), 100, 100, fill=False, ec=INK2, lw=1.5))
    a.add_patch(plt.Circle((0, 0), 40, fill=False, ec=C[2], lw=1.5, ls="--"))
    a.plot([0, 0], [0, 62], color=C[7], lw=2)
    for (x, y) in pts:
        a.scatter(x, y, s=60, color=C[0] if y == 40 else "#9ec5f4", edgecolor=SURF, zorder=3)
    for x in (-50, 50):
        a.add_patch(plt.Rectangle((x - 6, -14), 12, 28, color=INK2))
    a.text(0, 70, "forward", ha="center", color=C[7])
    a.text(62, 40, "front row\n(5 sensors)", va="center", fontsize=9, color=INK2)
    a.text(0, -66, "hitbox r = 40 px (green)", ha="center", fontsize=9, color=C[2])
    a.set_xlim(-75, 115); a.set_ylim(-75, 85); a.set_aspect("equal"); a.axis("off")
    a.set_title("Car: 5 x 3 sensors, 2 wheels")
    fig.text(0.33, 0.02, "yellow dots: coins (every 5th of 100 per lap shown)", ha="center", color=INK2, fontsize=10)
    save(fig, "01_setup.png")


# 2. memory fixes the sharp square (5x3) --------------------------------------------------
def fig_memory():
    fig, ax = plt.subplots(figsize=(9, 4.2))
    curves(ax, "S_all15_none", C[1], "no memory")
    curves(ax, "S_all15", C[0], "memory (two fading sums)")
    ax.set_xlabel("training steps (thousands)"); ax.set_ylabel("success on test drives")
    ax.set_ylim(-3, 103); ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_title("Sharp square, all 15 sensors, SAC: memory is the difference")
    ax.legend(loc="lower right")
    save(fig, "02_memory_curves.png")


# 3. no memory = jitter ----------------------------------------------------------------------
def fig_jitter():
    cases = json.loads((here / "data" / "cases.json").read_text())
    pairs = [("S_all15_none", "S_all15", "5x3, SAC, sharp"), ("B_sac_none", "B_sac_fade50", "4x3, SAC, sharp"),
             ("B_td3_none", "B_td3_stack4", "4x3, TD3, sharp"), ("E_split_sac_none", "E_split_sac_fade50", "4x3, SAC, split")]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for col, (key, title, unit) in enumerate([("steer_flips_per_100", "Steering changes side, per 100 steps", ""),
                                              ("mean_speed", "Average wheel speed (1 = full speed)", "")]):
        a = ax[col]
        for k, (g0, g1, lab) in enumerate(pairs):
            for j, (g, colr) in enumerate(((g0, C[1]), (g1, C[0]))):
                v = [cases[n][key] for n in cases if re.fullmatch(re.escape(g) + r"_s\d+", n)]
                y = k + (j - 0.5) * 0.36
                a.scatter(v, np.full(len(v), y), s=40, color=colr, edgecolor=SURF, linewidth=1.2, zorder=3,
                          label=(["no memory", "with memory"][j] if k == 0 else None))
                a.plot([np.mean(v)] * 2, [y - 0.14, y + 0.14], color=INK, lw=2)
                plotted.setdefault("jitter", {}).setdefault(key, {})[g] = [round(x, 2) for x in v]
        a.set_yticks(range(len(pairs)), [p[2] for p in pairs]); (a.yaxis_inverted() or a.invert_yaxis()); a.grid(axis="y", visible=False)
        a.set_title(title)
    ax[0].legend(loc="upper center", bbox_to_anchor=(1.1, 1.28), ncol=2)
    save(fig, "03_jitter.png")


# 4. whole cases ------------------------------------------------------------------------------
def fig_cases():
    cases = json.loads((here / "data" / "cases.json").read_text())
    v = np.array([x for r in cases.values() for x in r["cases"].values()]) * 100
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(v, bins=np.arange(0, 105, 5), color=C[0], edgecolor=SURF, linewidth=2)
    ax.set_xlabel("success within one case (one direction x one colour), %")
    ax.set_ylabel("number of cases")
    ax.set_title(f"{len(v)} cases from {len(cases)} trained cars: almost all near 0% or 100%")
    plotted["case_values"] = v.round(1).tolist()
    save(fig, "04_whole_cases.png")


# 5. staircase learning ---------------------------------------------------------------------
def fig_stairs():
    picks = [("B_sac_fade50_s2", "4x3 SAC fading, sharp"), ("E_split_sac_fade50_s2", "4x3 SAC fading, split"),
             ("W_L1act_s5", "1 sensor + own wheel speeds"), ("X_L1actdir_s1", "1 sensor + wheel speeds + direction flag")]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for (n, lab), col in zip(picks, C):
        L = log(n)
        ax.plot([r["step"] / 1000 for r in L], [r["success"] * 100 for r in L], color=col, label=lab, marker="o", ms=3)
        plotted.setdefault("stairs", {})[n] = [[r["step"], round(r["success"] * 100, 1)] for r in L]
    for y in (25, 50, 75):
        ax.axhline(y, color=INK2, lw=1, ls=":")
        ax.text(6, y + 1.5, f"{y // 25} of 4 cases", va="bottom", fontsize=9, color=INK2)
    ax.set_xlabel("training steps (thousands)"); ax.set_ylabel("success")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%"); ax.set_xlim(0, 820); ax.set_ylim(-3, 103)
    ax.set_title("Learning comes in steps of one case (25%) at a time")
    ax.legend(loc="lower right", fontsize=9)
    save(fig, "05_staircase.png")


# 6. memory kinds (4x3, SAC) -----------------------------------------------------------------
def fig_memory_kinds():
    sharp = [("B_sac_none", "no memory"), ("B_sac_stack4", "last 4 frames"), ("B_sac_stack8", "last 8 frames"),
             ("B_sac_fade50", "fading 0.5"), ("B_sac_fade75", "fading 0.75"), ("J_sac_multifade", "two fading (0.5, 0.8)"),
             ("F_sac_rnn4", "RNN, window 4"), ("F_sac_rnn8", "RNN, window 8"),
             ("J_carried_gru", "GRU, carried state"), ("J_carried_rnn", "RNN, carried state")]
    split = [("E_split_sac_none", "no memory"), ("E_split_sac_stack4", "last 4 frames"), ("E_split_sac_stack8", "last 8 frames"),
             ("E_split_sac_fade50", "fading 0.5"), ("E_split_sac_multifade", "two fading (0.5, 0.8)"),
             ("E_split_sac_rnn8", "RNN, window 8"), ("K_split_carried_gru", "GRU, carried state"),
             ("K_split_carried_rnn", "RNN, carried state")]
    fig, ax = plt.subplots(2, 1, figsize=(8.5, 9.5), gridspec_kw={"height_ratios": [10, 8], "hspace": 0.3})
    for a, rows, t in ((ax[0], sharp, "Sharp square"), (ax[1], split, "Split-colour square")):
        dots(a, [g for g, _ in rows], [f"{l}  (n={len(seeds(g))})" for g, l in rows],
             [C[1] if "none" in g else C[0] for g, _ in rows])
        a.set_title(t + " (4 x 3 car, SAC)")
    save(fig, "06_memory_kinds.png")


# 7. algorithm x memory ---------------------------------------------------------------------
def fig_algos():
    rows = [("B_td3_none", "TD3, no memory"), ("B_td3_stack4", "TD3, last 4 frames"), ("B_td3_fade50", "TD3, fading 0.5"),
            ("B_sac_none", "SAC, no memory"), ("B_sac_stack4", "SAC, last 4 frames"), ("B_sac_fade50", "SAC, fading 0.5"),
            ("B_ddpg_none", "DDPG, no memory"), ("B_ddpgv1", "DDPG, old repo settings")]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    dots(ax, [g for g, _ in rows], [f"{l}  (n={len(seeds(g))})" for g, l in rows],
         [C[1] if g.startswith("B_td3") else C[0] if g.startswith("B_sac") else C[2] for g, _ in rows])
    ax.set_title("Sharp square, 4 x 3 car: which memory works depends on the algorithm")
    save(fig, "07_algorithms.png")


# 8. can a bigger brain or longer school replace memory? -------------------------------------
def fig_controls():
    rows = [("B_sac_none", "SAC, small net (2x64)"), ("D_sacnone_big", "SAC, bigger net (3x128)"),
            ("B_td3_none", "TD3, small net"), ("D_td3none_big", "TD3, bigger net"), ("D_td3none_long", "TD3, 3x training"),
            ("B_sac_fade50", "SAC + fading memory"), ("D_td3stack4_long", "TD3 + last 4 frames, 3x training")]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    dots(ax, [g for g, _ in rows], [f"{l}  (n={len(seeds(g))})" for g, l in rows],
         [C[0] if ("fade" in g or "stack" in g) else C[1] for g, _ in rows])
    ax.set_title("No memory (orange): bigger nets and longer training help only partly")
    save(fig, "08_controls.png")


# 9-10. sensor ladder ------------------------------------------------------------------------
RUNG = [("all15", "all 15"), ("L5", "front 5"), ("L4", "front 4, no centre"), ("L2", "2 corners"), ("L1", "1 centre")]


def fig_ladder():
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True, gridspec_kw={"wspace": 0.15})
    for a, p, t in ((ax[0], "S_", "Sharp square (5 seeds)"), (ax[1], "T_", "Split-colour square (3 seeds)")):
        dots(a, [p + r for r, _ in RUNG], [l for _, l in RUNG], [C[k] for k in range(5)])
        a.set_title(t)
    fig.suptitle("Sensor ladder: what the actor sees (critic always sees all 15), two fading sums, SAC", y=1.03)
    save(fig, "09_ladder.png")
    fig, ax = plt.subplots(figsize=(9, 4.3))
    for k, (r, l) in enumerate(RUNG):
        curves(ax, "S_" + r, C[k], l, thin=False)
    ax.set_xlabel("training steps (thousands)"); ax.set_ylabel("success (mean of 5 seeds)")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%"); ax.set_ylim(-3, 103)
    ax.set_title("Sharp square: the front row alone learns fastest")
    ax.legend(loc="center right", fontsize=9)
    save(fig, "10_ladder_curves.png")
    plotted["steps_to_95"] = {p + r: [first95(n) for n in seeds(p + r)] for p in ("S_", "T_") for r, _ in RUNG}


# 11. one sensor ------------------------------------------------------------------------------
def fig_one_sensor():
    cases = json.loads((here / "data" / "cases.json").read_text())
    rows = [("S_L1", "sees: sensor (faded)"), ("W_L1act", "+ its own wheel speeds (faded)"),
            ("X_L1actdir", "+ direction flag (now)")]
    fig = plt.figure(figsize=(13, 6.6))
    a = fig.add_axes([0.2, 0.64, 0.62, 0.3])
    dots(a, [g for g, _ in rows], [l for _, l in rows], [C[7], C[0], C[2]])
    a.set_title("One centre sensor, sharp square, 5 seeds each")
    labels = ["A, black", "A, white", "B, black", "B, white"]
    for gi, g in enumerate(("W_L1act", "X_L1actdir")):
        for si, n in enumerate(seeds(g)):
            ax = fig.add_axes([0.06 + si * 0.185, 0.31 - gi * 0.27, 0.13, 0.17])
            m = np.array([[cases[n]["cases"][f"dir{d}_col{c}"] for c in (0, 1)] for d in (0, 1)]) * 100
            ax.imshow(m, cmap="Blues", vmin=0, vmax=100)
            for d in (0, 1):
                for c in (0, 1):
                    ax.text(c, d, f"{m[d, c]:.0f}", ha="center", va="center", fontsize=10,
                            color=SURF if m[d, c] > 60 else INK)
            ax.set_xticks([0, 1], ["black", "white"], fontsize=8); ax.set_yticks([0, 1], ["dir A", "dir B"], fontsize=8)
            ax.grid(False)
            ax.set_title(f"{'+ speeds' if gi == 0 else '+ flag'}, seed {si + 1}", fontsize=9, fontweight="normal")
            plotted.setdefault("one_sensor_cases", {})[n] = m.round(1).tolist()
    save(fig, "11_one_sensor.png")


# 12. critic sees more -----------------------------------------------------------------------
def fig_critic():
    mem = [("none", "no memory"), ("fade50", "fading 0.5"), ("multifade", "two fading"), ("stack4", "last 4"), ("stack8", "last 8")]
    fig, ax = plt.subplots(figsize=(9, 4))
    for k, (m, l) in enumerate(mem):
        a_ = finals(f"R_row_{m}_actorcritic"); g_ = finals(f"R_row_{m}_gridcritic")
        for x0, x1 in zip(a_, g_):
            ax.plot([x0, x1], [k, k], color=GRID, lw=1.5, zorder=1)
        ax.scatter(a_, [k] * len(a_), color=C[1], s=46, zorder=3, edgecolor=SURF, label="critic sees the same 4 sensors" if k == 0 else None)
        ax.scatter(g_, [k] * len(g_), color=C[0], s=46, zorder=3, edgecolor=SURF, label="critic sees all 12 sensors" if k == 0 else None)
        plotted.setdefault("critic", {})[m] = {"same": a_, "all": g_}
    ax.set_yticks(range(len(mem)), [l for _, l in mem]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_title("Actor sees only the front row (4 sensors), 4 x 3 car, SAC, 3 seeds")
    ax.legend(loc="lower left", fontsize=9)
    save(fig, "12_critic.png")


# 13. network size ---------------------------------------------------------------------------
def fig_size():
    groups = [("N_w16d1", "1x16"), ("N_w16", "2x16"), ("N_w32d1", "1x32"), ("N_w32", "2x32"), ("N_d1", "1x64"),
              ("S_all15", "2x64"), ("N_d3", "3x64"), ("N_w256", "2x256")]
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True, gridspec_kw={"wspace": 0.15})
    dots(ax[0], [g for g, _ in groups], [f"{l}  (n={len(seeds(g))})" for g, l in groups], [C[0]] * len(groups))
    ax[0].set_title("Final success")
    for k, (g, l) in enumerate(groups):
        v = [first95(n) for n in seeds(g)]
        got = [x / 1000 for x in v if x]
        ax[1].scatter(got, [k] * len(got), color=C[0], s=46, edgecolor=SURF, zorder=3)
        if len(got) < len(v):
            ax[1].text(1.01, k, f"{len(v) - len(got)} of {len(v)} never", va="center", fontsize=9, color=INK2, transform=ax[1].get_yaxis_transform())
        plotted.setdefault("size_steps95", {})[g] = v
    ax[1].grid(axis="y", visible=False)
    ax[1].set_xlim(0, 800); ax[1].set_title("Steps until first 95% (thousands)")
    fig.suptitle("Network size (layers x width), all 15 sensors, two fading sums, sharp square", y=1.03)
    save(fig, "13_net_size.png")


for f in (fig_setup, fig_memory, fig_jitter, fig_cases, fig_stairs, fig_memory_kinds, fig_algos, fig_controls,
          fig_ladder, fig_one_sensor, fig_critic, fig_size):
    f()
(here / "data" / "figures.json").write_text(json.dumps(plotted))
