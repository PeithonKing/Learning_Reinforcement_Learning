"""Record what a trained car does, step by step, for the renderers.

    .venv/bin/python record.py runs/<name> out.npz [--ckpt final.pt] [--cases all|D,I ...]
        [--start 5] [--steps 600] [--track <name>]

One drive per case. A case is "direction,invert" (0 or 1 each); --cases all = all 4.
Uses the batched Sim (checked step by step against the original env in verify.py),
so every kind of car works, including the one-sensor cars with --act-memory / --dir-input.

The .npz holds, per step t (0 = the start, before the first move) and drive i:
    pos (T+1, n, 2)      car centre, image coordinates (x right, y down), px
    ang (T+1, n)         heading, radians, sim convention (0 = +x, counter-clockwise, y up)
    sensor_xy (T+1, n, S, 2), sensors (T+1, n, S)   every sensor (also the ones the actor can't see)
    seen                 indices of the sensors the actor sees
    memory (T+1, n, F)   the actor's sensor memory (faded sums / stacked frames), as fed to it
    act (T, n, 2)        the actions in -1..1: wheel speeds (times 3 = original units), or dv with inertia
    wheel (T+1, n, 2)    the actual wheel speeds (original units -3..3)
    act_memory (T+1, n, A), flag (T+1, n)   extra inputs of the one-sensor cars (zeros if unused)
    reward (T, n)        coins this step;  coin_ptr (T+1, n)  index of the next coin
    coins (2, m, 2)      coin positions per direction, image coordinates
    direction, invert, start (n,);  track, cfg (json), ckpt
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sim import MAX_SPEED, H
from train import Actor, ActMemory, Memory, make_sim, visible

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("out")
p.add_argument("--ckpt", default="final.pt")
p.add_argument("--cases", nargs="+", default=["all"], help='"all" or "direction,invert" pairs, e.g. 0,0 1,1')
p.add_argument("--start", type=int, default=5, help="start waypoint (0..98)")
p.add_argument("--steps", type=int, default=600)
p.add_argument("--track", default=None, help="another track than the one it was trained on")
a = p.parse_args()

torch.set_num_threads(1)
ckpt = Path(a.run) / a.ckpt
data = torch.load(ckpt, weights_only=False)
cfg = dict(data["cfg"], max_steps=10 ** 9)
if a.track:
    cfg["track"] = a.track
cases = [(0, 0), (0, 1), (1, 0), (1, 1)] if a.cases == ["all"] else [tuple(map(int, c.split(","))) for c in a.cases]
d = np.array([c[0] for c in cases])
inv = np.array([c[1] for c in cases], bool)
n = len(cases)

sim = make_sim(cfg, n, 0)
sim.reset(start=np.full(n, a.start), direction=d, invert=inv)
actor = Actor(cfg, sim.obs_dim)
actor.load_state_dict(data["state"])
mem = Memory(n, sim.obs_dim, cfg)
mem.push(sim.obs(), mask=np.ones(n, bool))
am = ActMemory(n, cfg)
am.push(None, sim, mask=np.ones(n, bool))


def snapshot(obs):
    xy = sim.sensor_xy()
    return dict(pos=np.stack([sim.pos[:, 0], H - sim.pos[:, 1]], 1), ang=sim.ang.copy(), sensor_xy=xy,
                sensors=obs.copy(), memory=mem.get(), act_memory=am.m.reshape(n, -1).copy(),
                flag=am.flag[:, 0].copy(), coin_ptr=sim.ptr.copy(), wheel=sim.wheel.copy())


frames = [snapshot(sim.obs())]
acts, rewards = [], []
with torch.no_grad():
    for t in range(a.steps):
        act = actor(torch.from_numpy(am.state(mem))).numpy()
        obs, r, _ = sim.step(act * MAX_SPEED)
        mem.push(obs)
        am.push(act, sim)
        acts.append(act)
        rewards.append(r)
        frames.append(snapshot(obs))

out = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
out.update(act=np.stack(acts), reward=np.stack(rewards), coins=np.stack([sim.wp[0], sim.wp[1]]),
           seen=np.array(visible(cfg, sim.obs_dim)), direction=d, invert=inv, start=np.full(n, a.start),
           track=cfg["track"], cfg=json.dumps(data["cfg"]), ckpt=str(ckpt))
np.savez_compressed(a.out, **out)
total = out["reward"].sum(0)
print(a.out, " ".join(f"case {c}: {int(s)} coins" for c, s in zip(cases, total)))
