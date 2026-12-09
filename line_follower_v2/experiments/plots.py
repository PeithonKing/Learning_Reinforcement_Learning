"""Make comparison charts from finished runs into media/."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).parent


def seeds(group):
    out = []
    for f in sorted(here.glob(f"runs/{group}_s*/final.json")):
        rows = [json.loads(l) for l in (f.parent / "log.jsonl").read_text().splitlines()]
        out.append((json.loads(f.read_text())["final"], rows))
    return out


def bars(file, title, items):
    items = [(label, seeds(g)) for label, g in items]
    items = [(l, s) for l, s in items if s]
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(items) + 1.6))
    for i, (label, s) in enumerate(items):
        v = [100 * f["success"] for f, _ in s]
        ax.barh(i, np.mean(v), color="#4c78a8", alpha=0.75)
        ax.plot(v, [i] * len(v), "o", color="black", ms=5)
        ax.text(103, i, f"{np.mean(v):.0f}%  ({len(v)} seeds)", va="center")
    ax.set_yticks(range(len(items)), [l for l, _ in items])
    ax.invert_yaxis()
    ax.set_xlim(0, 128)
    ax.set_xticks(range(0, 101, 25))
    ax.set_xlabel("success after training (%)   bar = mean, dot = one seed")
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(here / "media" / file, dpi=160)
    plt.close(fig)


def curves(file, title, items):
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, g in items:
        s = seeds(g)
        if not s:
            continue
        n = min(len(r) for _, r in s)
        x = [r["step"] / 1000 for r in s[0][1][:n]]
        y = np.array([[100 * r["success"] for r in rows[:n]] for _, rows in s])
        line, = ax.plot(x, y.mean(0), lw=2.5, label=f"{label} ({len(s)} seeds)")
        ax.fill_between(x, y.min(0), y.max(0), alpha=0.12, color=line.get_color())
    ax.set_xlabel("training steps (thousands)")
    ax.set_ylabel("success (%)   line = mean, band = worst to best seed")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(here / "media" / file, dpi=160)
    plt.close(fig)


bars("square_sac.png", "Sharp square, SAC", [
    ("no memory", "B_sac_none"), ("no memory, bigger net", "D_sacnone_big"),
    ("4 stacked frames", "B_sac_stack4"), ("fading sum 0.5", "B_sac_fade50"),
    ("RNN, 4 frames", "F_sac_rnn4"), ("RNN, 8 frames", "F_sac_rnn8"),
    ("8 stacked frames", "B_sac_stack8"), ("fading sum 0.75", "B_sac_fade75"),
    ("two fading sums 0.5 + 0.8", "J_sac_multifade"),
    ("GRU, carried state", "J_carried_gru"), ("plain RNN, carried state", "J_carried_rnn")])
bars("square_td3.png", "Sharp square, TD3", [
    ("no memory", "B_td3_none"), ("no memory, bigger net", "D_td3none_big"),
    ("no memory, 3x training", "D_td3none_long"), ("stack 2", "B_td3_stack2"),
    ("stack 4", "B_td3_stack4"), ("stack 8", "B_td3_stack8"),
    ("fading 0.5", "B_td3_fade50"), ("fading 0.75", "B_td3_fade75")])
bars("split_square.png", "Split-colour square", [
    ("TD3, no memory", "E_split_td3_none"), ("TD3, stack 4", "E_split_td3_stack4"),
    ("TD3, fading 0.5", "E_split_td3_fade50"), ("SAC, no memory", "E_split_sac_none"),
    ("SAC, stack 4", "E_split_sac_stack4"), ("SAC, fading 0.5", "E_split_sac_fade50"),
    ("SAC, stack 8", "E_split_sac_stack8"),
    ("SAC, two fading sums", "E_split_sac_multifade"), ("SAC, RNN 8 frames", "E_split_sac_rnn8"),
    ("SAC, GRU carried", "K_split_carried_gru"), ("SAC, RNN carried", "K_split_carried_rnn")])
bars("split_round.png", "Split-colour rounded square, SAC", [
    ("no memory", "H_round_sac_none"), ("stack 4", "H_round_sac_stack4"),
    ("fading 0.5", "H_round_sac_fade50")])
bars("single_row.png", "Actor sees one row of 4 sensors, SAC, sharp square", [
    ("no memory | critic: full grid", "R_row_none_gridcritic"),
    ("no memory | critic: one row", "R_row_none_actorcritic"),
    ("fading 0.5 | critic: full grid", "R_row_fade50_gridcritic"),
    ("fading 0.5 | critic: one row", "R_row_fade50_actorcritic"),
    ("two fading sums | critic: full grid", "R_row_multifade_gridcritic"),
    ("two fading sums | critic: one row", "R_row_multifade_actorcritic"),
    ("stack 4 | critic: full grid", "R_row_stack4_gridcritic"),
    ("stack 4 | critic: one row", "R_row_stack4_actorcritic"),
    ("stack 8 | critic: full grid", "R_row_stack8_gridcritic"),
    ("stack 8 | critic: one row", "R_row_stack8_actorcritic")])
bars("ladder_square.png", "Sensor ladder, sharp square (critic sees 15)", [
    ("all 15, NO memory", "S_all15_none"),
    ("actor sees all 15", "S_all15"),
    ("front row, 5", "S_L5"),
    ("front, no centre, 4", "S_L4"),
    ("two corners, 2", "S_L2"),
    ("centre only, 1", "S_L1"),
])
curves("curves_ladder_square.png", "Sensor ladder, sharp square (critic sees 15)", [
    ("actor sees all 15", "S_all15"),
    ("front row, 5", "S_L5"),
    ("front, no centre, 4", "S_L4"),
    ("two corners, 2", "S_L2"),
    ("centre only, 1", "S_L1"),
])
bars("ladder_split.png", "Sensor ladder, split-colour square (critic sees 15)", [
    ("actor sees all 15", "T_all15"),
    ("front row, 5", "T_L5"),
    ("front, no centre, 4", "T_L4"),
    ("two corners, 2", "T_L2"),
    ("centre only, 1", "T_L1"),
])
curves("curves_ladder_split.png", "Sensor ladder, split-colour square (critic sees 15)", [
    ("actor sees all 15", "T_all15"),
    ("front row, 5", "T_L5"),
    ("front, no centre, 4", "T_L4"),
    ("two corners, 2", "T_L2"),
    ("centre only, 1", "T_L1"),
])
curves("sizes_square.png", "Network size (layers x width), all 15 sensors, sharp square", [
    ("2 x 16", "N_w16"), ("1 x 64", "N_d1"), ("2 x 64", "S_all15"), ("3 x 64", "N_d3"), ("2 x 256", "N_w256")])
curves("curves_square_sac.png", "Sharp square, SAC: learning", [
    ("no memory", "B_sac_none"), ("stack 4", "B_sac_stack4"), ("fading 0.5", "B_sac_fade50")])
curves("curves_split_sac.png", "Split-colour square, SAC: learning", [
    ("no memory", "E_split_sac_none"), ("stack 4", "E_split_sac_stack4"),
    ("fading 0.5", "E_split_sac_fade50")])
print("charts written to", here / "media")
