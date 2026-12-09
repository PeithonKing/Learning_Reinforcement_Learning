"""Recurrent SAC with a hidden state that is carried through the whole drive.

    .venv/bin/python train_rnn.py --name x --cell gru --track square_orig

Replay stores whole episodes. Each update takes random chunks of `seq` steps, starts
them from a blank state and ignores the first `burn` steps (they only rebuild the
state), except for chunks that begin at the real start of an episode.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sim import Sim, MAX_SPEED

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--carried", action="store_true", help="marker only: the hidden state is carried through the whole drive (this script always does)")
p.add_argument("--cell", default="gru", choices=["gru", "rnn"])
p.add_argument("--track", default="square_orig")
p.add_argument("--hidden", type=int, default=64)
p.add_argument("--seq", type=int, default=48)
p.add_argument("--burn", type=int, default=16)
p.add_argument("--batch", type=int, default=32, help="chunks per update")
p.add_argument("--steps", type=int, default=400_000)
p.add_argument("--every", type=int, default=32, help="env steps per gradient update")
p.add_argument("--warmup", type=int, default=5_000)
p.add_argument("--buffer", type=int, default=100_000)
p.add_argument("--envs", type=int, default=16)
p.add_argument("--max-steps", type=int, default=200)
p.add_argument("--gamma", type=float, default=0.99)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--lr-actor", type=float, default=3e-4)
p.add_argument("--tau", type=float, default=0.005)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--evals", type=int, default=30)


class Recurrent(nn.Module):
    """obs sequence -> recurrent layer -> (optionally joined with action) -> MLP."""

    def __init__(self, cfg, extra, out):
        super().__init__()
        h = cfg["hidden"]
        self.rnn = (nn.GRU if cfg["cell"] == "gru" else nn.RNN)(12, h, batch_first=True)
        self.head = nn.Sequential(nn.Linear(h + extra, h), nn.ReLU(), nn.Linear(h, out))

    def features(self, obs, state=None):
        return self.rnn(obs, state)

    def forward(self, feat, a=None):
        return self.head(feat if a is None else torch.cat([feat, a], -1))


def sample_action(actor, feat):
    mu, log_std = actor(feat).chunk(2, -1)
    std = log_std.clamp(-5, 2).exp()
    raw = torch.distributions.Normal(mu, std).rsample()
    logp = (torch.distributions.Normal(mu, std).log_prob(raw)
            - 2 * (np.log(2) - raw - F.softplus(-2 * raw)))
    return torch.tanh(raw), logp.sum(-1)


@torch.no_grad()
def evaluate(cfg, actor, horizon=600):
    s, d, i = (g.ravel() for g in np.meshgrid(np.arange(99), [0, 1], [0, 1], indexing="ij"))
    sim = Sim(len(s), cfg["track"], max_steps=10 ** 9)
    sim.reset(start=s, direction=d, invert=i.astype(bool))
    obs, state = sim.obs(), None
    rewards = np.zeros((horizon, sim.n))
    for t in range(horizon):
        feat, state = actor.features(torch.from_numpy(obs)[:, None], state)
        a = torch.tanh(actor(feat[:, 0])[:, :2]).numpy()
        obs, rewards[t], _ = sim.step(a * MAX_SPEED)
    total = rewards.sum(0)
    good = (rewards[-100:].sum(0) >= 30) & (total >= sim.m * 2)
    res = {"score": float(total.mean() * 200 / horizon), "success": float(good.mean())}
    for name, v in (("direction", d), ("colour", i)):
        res[f"success_by_{name}"] = [float(good[v == x].mean()) for x in (0, 1)]
    return res


def main(cfg):
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    out = Path(__file__).parent / "runs" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    n, T, L = cfg["envs"], cfg["max_steps"] + 1, cfg["seq"]
    sim = Sim(n, cfg["track"], max_steps=cfg["max_steps"], seed=cfg["seed"])
    cap = cfg["buffer"] // T  # episodes
    O = np.zeros((cap, T + 1, 12), np.float32)
    A = np.zeros((cap, T, 2), np.float32)
    R = np.zeros((cap, T), np.float32)
    size = head = 0

    actor = Recurrent(cfg, 0, 4)
    qs = nn.ModuleList([Recurrent(cfg, 2, 1) for _ in range(2)])
    qt = copy.deepcopy(qs)
    opt = torch.optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    qopt = torch.optim.Adam(qs.parameters(), lr=cfg["lr"])
    log_alpha = torch.tensor(np.log(0.1), dtype=torch.float32, requires_grad=True)
    aopt = torch.optim.Adam([log_alpha], lr=3e-4)

    total_iters = cfg["steps"] // n
    every_eval = max(total_iters // cfg["evals"], 1)
    it = updates = 0
    debt, done_r, best, t0 = 0.0, [], (-1.0, -1.0), time.time()
    log = open(out / "log.jsonl", "w")

    def save(path, step, res):
        torch.save({"cfg": cfg, "state": actor.state_dict(), "step": step, "eval": res}, path)

    save(out / "ckpt_00000000.pt", 0, None)
    while it < total_iters:
        sim.reset()  # all cars start and end their episodes together
        eo = np.zeros((n, T + 1, 12), np.float32)
        ea = np.zeros((n, T, 2), np.float32)
        er = np.zeros((n, T), np.float32)
        eo[:, 0], state = sim.obs(), None
        for t in range(T):
            with torch.no_grad():
                feat, state = actor.features(torch.from_numpy(eo[:, t:t + 1]), state)
                if it * n < cfg["warmup"]:
                    a = rng.uniform(-1, 1, (n, 2)).astype(np.float32)
                else:
                    a = sample_action(actor, feat[:, 0])[0].numpy()
            ea[:, t] = a
            eo[:, t + 1], er[:, t], _ = sim.step(a * MAX_SPEED)
            it += 1

            if size and it * n >= cfg["warmup"]:
                debt += n / cfg["every"]
            while debt >= 1:
                debt -= 1
                updates += 1
                B = cfg["batch"]
                e = rng.integers(0, size, B)
                # a third of the extra range clips to the ends, so edges are sampled too
                s0 = np.clip(rng.integers(-L // 2, T - L // 2 + 1, B), 0, T - L)
                ix = s0[:, None] + np.arange(L + 1)
                o = torch.from_numpy(O[e[:, None], ix])
                ba = torch.from_numpy(A[e[:, None], ix[:, :L]])
                br = torch.from_numpy(R[e[:, None], ix[:, :L]])
                w = torch.from_numpy(((np.arange(L)[None] >= cfg["burn"])
                                      | (s0[:, None] == 0)).astype(np.float32))
                wsum = w.sum()
                with torch.no_grad():
                    a2, logp2 = sample_action(actor, actor.features(o)[0][:, 1:])
                    nq = torch.stack([q(q.features(o)[0][:, 1:], a2)[..., 0] for q in qt]).min(0).values
                    y = br + cfg["gamma"] * (nq - log_alpha.exp() * logp2)
                feats = [q.features(o[:, :L])[0] for q in qs]
                qloss = sum((w * (q(f, ba)[..., 0] - y) ** 2).sum() / wsum
                            for q, f in zip(qs, feats))
                qopt.zero_grad()
                qloss.backward()
                nn.utils.clip_grad_norm_(qs.parameters(), 10.0)
                qopt.step()

                qs.requires_grad_(False)
                pa, logp = sample_action(actor, actor.features(o[:, :L])[0])
                q = torch.stack([q(f.detach(), pa)[..., 0] for q, f in zip(qs, feats)]).min(0).values
                aloss = (w * (log_alpha.exp().detach() * logp - q)).sum() / wsum
                opt.zero_grad()
                aloss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
                opt.step()
                qs.requires_grad_(True)
                al = -(log_alpha * (w * (logp.detach() - 2.0)).sum() / wsum)
                aopt.zero_grad()
                al.backward()
                aopt.step()
                with torch.no_grad():
                    for ps, pt in zip(qs.parameters(), qt.parameters()):
                        pt.lerp_(ps, cfg["tau"] * 4)  # fewer updates, faster target

            if it % every_eval == 0 or it == total_iters:
                res = evaluate(cfg, actor)
                row = {"step": it * n, "updates": updates, "sec": round(time.time() - t0, 1),
                       "train_reward": float(np.mean(done_r[-100:])) if done_r else 0.0, **res}
                log.write(json.dumps(row) + "\n")
                log.flush()
                save(out / f"ckpt_{it * n:08d}.pt", it * n, res)
                if (res["success"], res["score"]) > best:
                    best = (res["success"], res["score"])
                    save(out / "best.pt", it * n, res)
            if it == total_iters:
                break
        else:
            idx = (head + np.arange(n)) % cap
            O[idx], A[idx], R[idx] = eo, ea, er
            head, size = (head + n) % cap, min(size + n, cap)
            done_r += er.sum(1).tolist()

    final = evaluate(cfg, actor)
    save(out / "final.pt", cfg["steps"], final)
    b = torch.load(out / "best.pt", weights_only=False)
    (out / "final.json").write_text(json.dumps(
        {"final": final, "best": b["eval"], "best_step": b["step"],
         "params": sum(q.numel() for q in actor.parameters()),
         "seconds": time.time() - t0}, indent=1))
    print(f"{cfg['name']} final {final['success']:.2f} {final['score']:.0f} "
          f"best {b['eval']['success']:.2f} {b['eval']['score']:.0f} {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(vars(p.parse_args()))
