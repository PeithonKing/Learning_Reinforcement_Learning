"""How do the trained cars do on tracks they never saw? Same test as training (all 396 starts, 600 steps).

    .venv/bin/python test_tracks.py [--jobs 8]      -> ../tracks/results.json + a table on screen
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from sim import Sim
from train import Actor, evaluate

TR = Path(__file__).resolve().parent.parent / "tracks"
NEW = ["pentagon", "triangle", "star", "zigzag", "heart", "meander"]
OLD = ["hexagon", "square_orig", "rounded_square_orig"]
GROUPS = {  # label: run name prefix (all seeds); trained on the sharp square unless said
    "4x3 memory": "B_sac_fade50_s", "4x3 no memory": "B_sac_none_s",
    "5x3 memory": "S_all15_s", "5x3 no memory": "S_all15_none_s",
    "front row 5": "S_L5_s", "2 corners": "S_L2_s", "1 dot + own moves": "W_L1act_s",
    "1 dot + moves + flag": "X_L1actdir_s", "5x3 memory, split-trained": "T_all15_s",
}
RUNS = Path(__file__).resolve().parent / "runs"


def track_name(t):
    return str(TR / t) if t in NEW else t


def job(args):
    run, track = args
    torch.set_num_threads(1)
    if run == "LF1":
        return run, track, lf1(track)
    data = torch.load(RUNS / run / "final.pt", weights_only=False)
    cfg = data["cfg"]
    actor = Actor(cfg, cfg["rows"] * cfg["cols"])
    actor.load_state_dict(data["state"])
    return run, track, evaluate(cfg, actor, track=track_name(track))["success"]


@torch.no_grad()
def lf1(track):
    """LF1's DQN car, same test (3 actions)."""
    LF1 = str(__import__("sim").REPO / "line_follower_v0")
    sys.path.insert(0, LF1)
    from models import DQN
    d = torch.load(f"{LF1}/dqn_linefollower.pth", map_location="cpu", weights_only=False)
    g = d["sensor_grid"]
    net = DQN(g[0] * g[1], int(d["action_dim"]), d["hidden_dim"], d["hidden_layers"])
    net.load_state_dict(d["state_dict"])
    acts = np.array(((0, 1), (1, 1), (1, 0)), np.float32) * 3
    s, dd, i = (x.ravel() for x in np.meshgrid(np.arange(99), [0, 1], [0, 1], indexing="ij"))
    sim = Sim(len(s), track_name(track), (g[0], g[1], d["x_spacing"], d["y_spacing"]), hitbox=d["hitbox"],
              max_steps=10 ** 9)
    sim.reset(start=s, direction=dd, invert=i.astype(bool))
    obs, rew = sim.obs(), np.zeros((600, sim.n))
    for t in range(600):
        obs, rew[t], _ = sim.step(acts[net(torch.from_numpy(obs)).argmax(1).numpy()])
    good = (rew[-100:].sum(0) >= 30) & (rew.sum(0) >= sim.m * 2)
    return float(good.mean())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    runs = ["LF1"] + [r.name for pre in GROUPS.values() for r in sorted(RUNS.glob(pre + "*"))]
    tracks = OLD + NEW
    with Pool(a.jobs) as pool:
        res = pool.map(job, [(r, t) for r in runs for t in tracks], chunksize=1)
    table = {}
    for run, track, s in res:
        table.setdefault(run, {})[track] = s
    json.dump(table, open(TR / "results.json", "w"), indent=1)
    print(f"{'':22}" + "".join(f"{t[:9]:>10}" for t in tracks))
    rows = [("LF1 (DQN)", ["LF1"])] + [(lab, [r for r in runs if r.startswith(pre)]) for lab, pre in GROUPS.items()]
    for lab, rs in rows:
        if rs:
            print(f"{lab:22}" + "".join(f"{100 * np.mean([table[r][t] for r in rs]):9.0f}%" for t in tracks)
                  + f"   ({len(rs)} seeds)")
    best = max(((r, t, table[r][t]) for r in runs for t in NEW), key=lambda x: x[2])
    print("\nbest single car on a new track:", best)
