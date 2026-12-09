"""Success of each of the 4 cases (direction x colour) at every checkpoint -> runs/<run>/cases.json
    .venv/bin/python case_curves.py runs/B_sac_fade50_s1 ..."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sim import MAX_SPEED
from train import Actor, ActMemory, Memory, make_sim

torch.set_num_threads(1)
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("runs", nargs="+", type=Path, help="run folders, e.g. runs/my_memory_fade50_s1")
for run in ap.parse_args().runs:
    rows = []
    for ck in sorted(run.glob("ckpt_*.pt")):
        data = torch.load(ck, weights_only=False)
        c = dict(data["cfg"], max_steps=10 ** 9)
        s, d, i = (g.ravel() for g in np.meshgrid(np.arange(0, 99, 4), [0, 1], [0, 1], indexing="ij"))
        sim = make_sim(c, len(s), 0)
        sim.reset(start=s, direction=d, invert=i.astype(bool))
        actor = Actor(c, sim.obs_dim)
        actor.load_state_dict(data["state"])
        mem = Memory(sim.n, sim.obs_dim, c)
        mem.push(sim.obs(), mask=np.ones(sim.n, bool))
        am = ActMemory(sim.n, c)
        am.push(None, sim, mask=np.ones(sim.n, bool))
        rew = np.zeros((600, sim.n))
        with torch.no_grad():
            for t in range(600):
                a = actor(torch.from_numpy(am.state(mem))).numpy()
                obs, rew[t], _ = sim.step(a * MAX_SPEED)
                mem.push(obs)
                am.push(a, sim)
        good = (rew[-100:].sum(0) >= 30) & (rew.sum(0) >= sim.m * 2)
        rows.append(dict(step=int(ck.stem.split("_")[1]), cases=[float(good[(d == x) & (i == y)].mean()) for x in (0, 1) for y in (0, 1)]))
    (run / "cases.json").write_text(json.dumps(rows))
    print(run.name, " ".join("".join(str(min(9, int(v * 10))) for v in r["cases"]) for r in rows), flush=True)
