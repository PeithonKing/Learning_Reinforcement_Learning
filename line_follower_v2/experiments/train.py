"""Train one continuous-action agent (DDPG, TD3 or SAC) on the batched line follower.

    .venv/bin/python train.py --name x --algo td3 --memory-mode stack --k 4

Network outputs two numbers in [-1, 1], times 3 = left and right wheel speed.
Writes runs/<name>/{config.json, log.jsonl, ckpt_*.pt, best.pt, final.pt, final.json}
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

from sim import Sim, MAX_SPEED, H

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--algo", default="td3", choices=["ddpg", "td3", "sac"])
p.add_argument("--track", default="square_orig")
p.add_argument("--memory-mode", default="none", choices=["none", "stack", "fade", "multifade", "rnn", "gru"])
p.add_argument("--k", type=int, default=4, help="frames kept for stack / rnn / gru")
p.add_argument("--gap", type=int, default=1, help="steps between kept frames")
p.add_argument("--decay", type=float, default=0.5, help="fade: m = o + decay * m")
p.add_argument("--decays", default="0.5,0.8", help="multifade: one fading sum per value")
p.add_argument("--actor-sensors", default="all",
               help="all | front (front sensor row) | sensor numbers such as 0,4")
p.add_argument("--critic-sensors", default="grid", choices=["grid", "actor"],
               help="grid: critic sees all sensors; actor: same as the actor")
p.add_argument("--rows", type=int, default=4)
p.add_argument("--cols", type=int, default=3)
p.add_argument("--xs", type=int, default=40)
p.add_argument("--ys", type=int, default=20)
p.add_argument("--hidden", type=int, default=64)
p.add_argument("--layers", type=int, default=2)
p.add_argument("--gamma", type=float, default=0.99)
p.add_argument("--lr", type=float, default=1e-3, help="critic")
p.add_argument("--lr-actor", type=float, default=3e-4)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--buffer", type=int, default=100_000)
p.add_argument("--envs", type=int, default=16)
p.add_argument("--steps", type=int, default=600_000, help="total env steps")
p.add_argument("--ratio", type=float, default=0.25, help="gradient updates per env step")
p.add_argument("--warmup", type=int, default=5_000)
p.add_argument("--random-warmup", type=int, default=1, help="random actions during warmup")
p.add_argument("--tau", type=float, default=0.005)
p.add_argument("--noise", type=float, default=0.2)
p.add_argument("--actor-reg", type=float, default=0.0,
               help="DDPG/TD3: >0 scales Q to size 1 and penalises large pre-tanh outputs")
p.add_argument("--timeout-terminal", action="store_true",
               help="original behaviour: treat the time limit as a real episode end")
p.add_argument("--act-memory", action="store_true",
               help="also feed past wheel speeds, faded with the same rate(s) as the sensors (fade / multifade)")
p.add_argument("--dir-input", action="store_true",
               help="also feed 1 if heading along the track's required direction, else 0 (current value, not faded)")
p.add_argument("--accel", type=float, default=0.0,
               help="inertia: actions are accelerations (wheel-speed units/s at full action); the actor also gets its wheel speeds")
p.add_argument("--max-steps", type=int, default=200)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--evals", type=int, default=30)


def mlp(i, o, hidden, layers):
    mods, d = [], i
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.ReLU()]
        d = hidden
    mods.append(nn.Linear(d, o))
    return nn.Sequential(*mods)


class Body(nn.Module):
    """MLP, or a recurrent layer over the last k frames (oldest first, blank start) + MLP."""

    def __init__(self, cfg, obs_dim, extra, out):
        super().__init__()
        mode, self.k, self.o = cfg["memory_mode"], cfg["k"], obs_dim
        self.seq = obs_dim * self.k if mode in ("rnn", "gru", "stack") else obs_dim
        if mode == "multifade":
            self.seq = obs_dim * len(cfg["decays"].split(","))
        self.rnn = None
        h, L = cfg["hidden"], cfg["layers"]
        if mode in ("rnn", "gru"):
            self.rnn = (nn.RNN if mode == "rnn" else nn.GRU)(obs_dim, h, batch_first=True)
            self.net = mlp(h + extra, out, h, max(L - 1, 1))
        else:
            self.net = mlp(self.seq + extra, out, h, L)

    def forward(self, s, a=None):
        if self.rnn is not None:
            frames = s.view(len(s), self.k, self.o).flip(1)  # stored newest first
            s = self.rnn(frames)[0][:, -1]
        return self.net(s if a is None else torch.cat([s, a], 1))


def visible(cfg, obs_dim):
    """Sensor numbers the actor can see."""
    which = cfg.get("actor_sensors", "all")
    if which == "all":
        return list(range(obs_dim))
    if which == "front":
        return list(range(cfg["rows"]))  # first `rows` sensors form the front row
    return [int(i) for i in which.split(",")]


def columns(cfg, dim, obs_dim):
    """Matching columns of a flattened memory made of frames of obs_dim sensors."""
    return [f + j for f in range(0, dim, obs_dim) for j in visible(cfg, obs_dim)]


class Actor(nn.Module):
    def __init__(self, cfg, obs_dim):
        super().__init__()
        self.sac = cfg["algo"] == "sac"
        seen = len(visible(cfg, obs_dim))
        frames = cfg["k"] if cfg["memory_mode"] in ("stack", "rnn", "gru") else (
            len(cfg["decays"].split(",")) if cfg["memory_mode"] == "multifade" else 1)
        self.cols = columns(cfg, frames * obs_dim, obs_dim)
        extra = act_inputs(cfg)
        self.cols += [frames * obs_dim + j for j in range(extra)]  # action fades sit at the end
        self.body = Body(cfg, seen, extra, 4 if self.sac else 2)

    def forward(self, s):
        """Deterministic action."""
        out = self.raw(s)
        return torch.tanh(out[:, :2])

    def raw(self, s):
        return self.body(s[:, self.cols])

    def sample(self, s):
        """SAC: random action and its log probability."""
        mu, log_std = self.raw(s).chunk(2, 1)
        std = log_std.clamp(-5, 2).exp()
        dist = torch.distributions.Normal(mu, std)
        raw = dist.rsample()
        logp = dist.log_prob(raw) - 2 * (np.log(2) - raw - F.softplus(-2 * raw))
        return torch.tanh(raw), logp.sum(1)


class Memory:
    """What the network gets to see: current frame, stacked frames, or fading sum."""

    def __init__(self, n, obs_dim, cfg):
        self.mode, self.gap, self.decay = cfg["memory_mode"], cfg["gap"], cfg["decay"]
        k = cfg["k"] if self.mode in ("stack", "rnn", "gru") else 1
        if self.mode == "multifade":
            self.decays = np.array([float(x) for x in cfg["decays"].split(",")], np.float32)
            k = len(self.decays)
            self.gap = 1
        self.o = np.zeros((n, (k - 1) * self.gap + 1, obs_dim), np.float32)
        self.dim = k * obs_dim

    def push(self, obs, mask=None):
        """Add one frame to all cars, or (mask) restart those cars with this frame."""
        if mask is not None:
            self.o[mask] = 0
            if self.mode == "multifade":
                self.o[mask] = obs[mask, None]
            else:
                self.o[mask, 0] = obs[mask]
        elif self.mode == "fade":
            self.o[:, 0] = obs + self.decay * self.o[:, 0]
        elif self.mode == "multifade":
            self.o = obs[:, None] + self.decays[None, :, None] * self.o
        else:
            self.o = np.roll(self.o, 1, 1)
            self.o[:, 0] = obs

    def get(self):
        return self.o[:, ::self.gap].reshape(len(self.o), -1).copy()


def act_rates(cfg):
    """Fade rates for past wheel speeds: the sensors' rate(s), or none."""
    if not cfg.get("act_memory"):
        return []
    if cfg["memory_mode"] == "multifade":
        return [float(x) for x in cfg["decays"].split(",")]
    assert cfg["memory_mode"] == "fade", "extra inputs need fade or multifade"
    return [cfg["decay"]]


def act_inputs(cfg):
    """Extra inputs: faded wheel speeds (2 per fade rate) + the raw direction flag (1)."""
    return 2 * len(act_rates(cfg)) + bool(cfg.get("dir_input")) + 2 * bool(cfg.get("accel"))


def heading_ok(sim):
    """1 where the car points along the required direction of the nearest bit of track."""
    here = np.stack([sim.pos[:, 0], H - sim.pos[:, 1]], 1)
    wp = sim.wp[sim.dir]  # (n, m, 2), image coordinates, in this car's direction
    j = np.linalg.norm(wp - here[:, None], axis=2).argmin(1)
    k = np.arange(sim.n)
    tangent = wp[k, (j + 1) % sim.m] - wp[k, j]
    heading = np.stack([np.cos(sim.ang), -np.sin(sim.ang)], 1)
    return ((tangent * heading).sum(1) > 0).astype(np.float32)


class ActMemory:
    """Extra inputs: fading sums of past wheel speeds (m = a + decay * m, 0 at the start of a
    drive) and/or the direction flag as it is right now (not faded)."""

    def __init__(self, n, cfg):
        self.d = np.array(act_rates(cfg), np.float32)
        self.dir = bool(cfg.get("dir_input"))
        self.on = act_inputs(cfg) > 0
        self.m = np.zeros((n, len(self.d), 2), np.float32)
        self.flag = np.ones((n, 1), np.float32)
        self.acc = bool(cfg.get("accel"))
        self.v = np.zeros((n, 2), np.float32)          # inertia: current wheel speeds / MAX_SPEED

    def push(self, a, sim, mask=None):
        if not self.on:
            return
        if self.acc:
            self.v = (sim.wheel / MAX_SPEED).astype(np.float32)
        if self.dir:
            self.flag[:, 0] = heading_ok(sim) if mask is None else np.where(mask, heading_ok(sim), self.flag[:, 0])
        if mask is not None:
            self.m[mask] = 0
        elif len(self.d):
            self.m = a[:, None, :] + self.d[None, :, None] * self.m

    def state(self, mem):
        if not self.on:
            return mem.get()
        parts = ([mem.get(), self.m.reshape(len(self.m), -1)] + ([self.flag] if self.dir else [])
                 + ([self.v] if self.acc else []))
        return np.concatenate(parts, 1)


def make_sim(cfg, n, seed):
    return Sim(n, cfg["track"], (cfg["rows"], cfg["cols"], cfg["xs"], cfg["ys"]),
               max_steps=cfg["max_steps"], seed=seed, accel=cfg.get("accel", 0.0))


@torch.no_grad()
def evaluate(cfg, actor, horizon=600, track=None):
    """Noise-free policy from every start point, both directions, both colours."""
    c = dict(cfg, track=track or cfg["track"], max_steps=10 ** 9)
    s, d, i = (g.ravel() for g in np.meshgrid(np.arange(99), [0, 1], [0, 1], indexing="ij"))
    sim = make_sim(c, len(s), 0)
    sim.reset(start=s, direction=d, invert=i.astype(bool))
    mem = Memory(sim.n, sim.obs_dim, c)
    mem.push(sim.obs(), mask=np.ones(sim.n, bool))
    am = ActMemory(sim.n, c)
    am.push(None, sim, mask=np.ones(sim.n, bool))
    rewards = np.zeros((horizon, sim.n))
    for t in range(horizon):
        a = actor(torch.from_numpy(am.state(mem))).numpy()
        obs, rewards[t], _ = sim.step(a * MAX_SPEED)
        mem.push(obs)
        am.push(a, sim)
    total = rewards.sum(0)
    alive = rewards[-100:].sum(0) >= 30  # still collecting coins at the end
    good = alive & (total >= sim.m * 2)  # and at least two laps done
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
    n, algo = cfg["envs"], cfg["algo"]
    sim = make_sim(cfg, n, cfg["seed"])
    sim.reset()
    mem = Memory(n, sim.obs_dim, cfg)
    mem.push(sim.obs(), mask=np.ones(n, bool))
    am = ActMemory(n, cfg)
    am.push(None, sim, mask=np.ones(n, bool))
    A = act_inputs(cfg)
    assert not (A and cfg["memory_mode"] in ("rnn", "gru")), "extra inputs work with MLP memories only"
    cap = cfg["buffer"]
    B = {k: np.zeros((cap, mem.dim + A), np.float32) for k in ("s", "s2")}
    B.update(a=np.zeros((cap, 2), np.float32), r=np.zeros(cap, np.float32),
             d=np.zeros(cap, np.float32))
    size = head = 0
    actor = Actor(cfg, sim.obs_dim)
    target = copy.deepcopy(actor)
    q_cols = (list(range(mem.dim + A)) if cfg["critic_sensors"] == "grid" else actor.cols)
    q_obs = sim.obs_dim if cfg["critic_sensors"] == "grid" else len(visible(cfg, sim.obs_dim))
    qs = nn.ModuleList([Body(cfg, q_obs, 2 + A, 1) for _ in range(1 if algo == "ddpg" else 2)])
    qt = copy.deepcopy(qs)
    opt = torch.optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    qopt = torch.optim.Adam(qs.parameters(), lr=cfg["lr"])
    log_alpha = torch.tensor(np.log(0.1), dtype=torch.float32, requires_grad=True)
    aopt = torch.optim.Adam([log_alpha], lr=3e-4)

    iters = cfg["steps"] // n
    every = max(iters // cfg["evals"], 1)
    debt, updates, ep_r, done_r = 0.0, 0, np.zeros(n), []
    best, t0 = (-1.0, -1.0), time.time()
    log = open(out / "log.jsonl", "w")

    def save(path, step, res):
        torch.save({"cfg": cfg, "state": actor.state_dict(), "step": step, "eval": res}, path)

    save(out / "ckpt_00000000.pt", 0, None)
    for it in range(iters):
        step = it * n
        state = am.state(mem)
        if step < cfg["warmup"] and cfg["random_warmup"]:
            a = rng.uniform(-1, 1, (n, 2)).astype(np.float32)
        else:
            with torch.no_grad():
                s_t = torch.from_numpy(state)
                if algo == "sac":
                    a = actor.sample(s_t)[0].numpy()
                else:
                    a = actor(s_t).numpy()
                    a = np.clip(a + rng.normal(0, cfg["noise"], a.shape), -1, 1).astype(np.float32)
        obs, r, done = sim.step(a * MAX_SPEED)
        mem.push(obs)
        am.push(a, sim)
        idx = (head + np.arange(n)) % cap
        B["s"][idx], B["s2"][idx], B["a"][idx], B["r"][idx] = state, am.state(mem), a, r
        B["d"][idx] = done if cfg["timeout_terminal"] else 0
        head, size = (head + n) % cap, min(size + n, cap)
        ep_r += r
        if done.any():
            done_r += ep_r[done].tolist()
            ep_r[done] = 0
            sim.reset(done)
            mem.push(sim.obs(), mask=done)
            am.push(None, sim, mask=done)

        if size >= cfg["warmup"]:
            debt += n * cfg["ratio"]
        while debt >= 1:
            debt -= 1
            updates += 1
            j = rng.integers(0, size, cfg["batch"])
            s, s2, ba, br, bd = (torch.from_numpy(B[k][j]) for k in ("s", "s2", "a", "r", "d"))
            with torch.no_grad():
                if algo == "sac":
                    a2, logp2 = actor.sample(s2)
                else:
                    a2 = target(s2)
                    if algo == "td3":
                        a2 = (a2 + (torch.randn_like(a2) * 0.2).clamp(-0.5, 0.5)).clamp(-1, 1)
                nq = torch.stack([q(s2[:, q_cols], a2) for q in qt]).min(0).values[:, 0]
                if algo == "sac":
                    nq = nq - log_alpha.exp() * logp2
                y = br + cfg["gamma"] * (1 - bd) * nq
            qloss = sum(F.mse_loss(q(s[:, q_cols], ba)[:, 0], y) for q in qs)
            qopt.zero_grad()
            qloss.backward()
            qopt.step()
            if algo != "td3" or updates % 2 == 0:
                qs.requires_grad_(False)
                if algo == "sac":
                    pa, logp = actor.sample(s)
                    q = torch.stack([q(s[:, q_cols], pa) for q in qs]).min(0).values[:, 0]
                    aloss = (log_alpha.exp().detach() * logp - q).mean()
                else:
                    raw = actor.raw(s)[:, :2]
                    q = qs[0](s[:, q_cols], torch.tanh(raw))
                    aloss = -q.mean()
                    if cfg["actor_reg"] > 0:
                        aloss = aloss / q.abs().mean().detach() + cfg["actor_reg"] * raw.pow(2).mean()
                opt.zero_grad()
                aloss.backward()
                opt.step()
                qs.requires_grad_(True)
                if algo == "sac":
                    al = -(log_alpha * (logp.detach() - 2.0)).mean()  # target entropy -2
                    aopt.zero_grad()
                    al.backward()
                    aopt.step()
                with torch.no_grad():
                    for src, dst in ((actor, target), (qs, qt)):
                        for ps, pt in zip(src.parameters(), dst.parameters()):
                            pt.lerp_(ps, cfg["tau"])

        if (it + 1) % every == 0 or it == iters - 1:
            res = evaluate(cfg, actor)
            row = {"step": step + n, "updates": updates, "sec": round(time.time() - t0, 1),
                   "train_reward": float(np.mean(done_r[-100:])) if done_r else 0.0, **res}
            log.write(json.dumps(row) + "\n")
            log.flush()
            save(out / f"ckpt_{step + n:08d}.pt", step + n, res)
            if (res["success"], res["score"]) > best:
                best = (res["success"], res["score"])
                save(out / "best.pt", step + n, res)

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
