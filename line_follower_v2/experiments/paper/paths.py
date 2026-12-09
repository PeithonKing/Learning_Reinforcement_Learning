"""Draw one test drive per case (direction x colour) for a trained car.

    .venv/bin/python paper/paths.py RUN OUT.png [--start 10] [--steps 600] [--title TEXT]
"""
import argparse, sys
from pathlib import Path
import numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
import train
from sim import MAX_SPEED, H
p = argparse.ArgumentParser(); p.add_argument("run"); p.add_argument("out")
p.add_argument("--start", type=int, default=10); p.add_argument("--steps", type=int, default=600)
p.add_argument("--title", default=None)
a = p.parse_args()
ck = torch.load(here.parent / "runs" / a.run / "final.pt", weights_only=False); cfg = ck["cfg"]
sim = train.make_sim(dict(cfg, max_steps=10 ** 9), 4, 0)
actor = train.Actor(cfg, sim.obs_dim); actor.load_state_dict(ck["state"]); actor.eval()
cases = [(0, 0), (1, 1), (0, 1), (1, 0)]
sim.reset(start=np.full(4, a.start), direction=np.array([d for d, _ in cases]), invert=np.array([i for _, i in cases], bool))
mem = train.Memory(4, sim.obs_dim, cfg); mem.push(sim.obs(), mask=np.ones(4, bool))
am = train.ActMemory(4, cfg); am.push(None, sim, mask=np.ones(4, bool))
P, R = [], np.zeros((a.steps, 4))
with torch.no_grad():
    for t in range(a.steps):
        act = actor(torch.from_numpy(am.state(mem))).numpy()
        obs, R[t], _ = sim.step(act * MAX_SPEED); mem.push(obs); am.push(act, sim); P.append(sim.pos.copy())
P = np.array(P)
fig, ax = plt.subplots(1, 4, figsize=(18, 4.4), facecolor="#fcfcfb")
for k, (d, i) in enumerate(cases):
    ax[k].imshow(~(sim.img ^ bool(i)), cmap="gray", vmin=0, vmax=1)
    n = a.steps if R[:, k].sum() >= 100 else min(150, a.steps)
    ax[k].plot(P[:n, k, 0], H - P[:n, k, 1], color="#e34948", lw=1)
    ax[k].plot(P[0, k, 0], H - P[0, k, 1], "o", color="#1baf7a", ms=9)
    ax[k].set_xlim(0, 800); ax[k].set_ylim(500, 0)
    ax[k].set_title(f"direction {'AB'[d]}, {'white line on black' if i else 'black line on white'}\n"
                    f"coins in {a.steps} steps: {R[:, k].sum():.0f}" + ("" if n == a.steps else f"  (path: first {n} steps)"), fontsize=11)
    ax[k].axis("off")
fig.suptitle((a.title or a.run) + "   (green dot = start, red = path)", fontsize=13)
plt.tight_layout(); plt.savefig(a.out, dpi=80, facecolor="#fcfcfb")
print("wrote", a.out)
