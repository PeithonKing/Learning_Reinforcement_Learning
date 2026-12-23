"""Off-policy SAC for SuperTuxKart, written from scratch (plain PyTorch).

CPU processes play the game, the GPU learns, nobody waits for each other.
Two continuous actions (steer, acceleration) plus a 4-way choice (nitro, fire).

    python train.py --name drive_fade_s1 --obs state --memory fade --hours 1
    python train.py --name items_s1 --obs state --items --init runs/drive_fade_s1/best.pt
    python train.py --name cam_s1 --obs camera --memory fade --hours 3
"""
import argparse
import copy
import json
import math
import os
import queue
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
STATE_DIM = 159


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--obs", default="state", choices=["state", "camera"])
    p.add_argument("--memory", default="fade", choices=["none", "fade"])
    p.add_argument("--decay", type=float, default=0.8, help="fade: m = decay*m + (1-decay)*o")
    p.add_argument("--items", action="store_true", help="allow nitro/fire and reward the lead")
    p.add_argument("--task", default="race", choices=["race", "solo", "pro_solo", "pro_race", "pro_fire"],
                   help="solo: alone on the track, buttons are nitro and drift")
    p.add_argument("--reward", default="plain", choices=["plain", "squared", "lap"], help="solo and pro")
    p.add_argument("--kart", default="pidgin", help="pro tasks: the kart we drive, or random (needs --any-kart)")
    p.add_argument("--any-kart", action="store_true", help="the network is told which kart it drives")
    p.add_argument("--free-boost", action="store_true", help="pro_solo: time trial with 20 free zippers")
    p.add_argument("--snap-every", type=float, default=20, help="seconds between kept policy copies")
    p.add_argument("--init-policy", help="start from the policy in this file; critics start fresh")
    p.add_argument("--actor-delay", type=int, default=0, help="updates during which only the critics learn")
    p.add_argument("--lead-weight", type=float, default=0.5, help="pro_race: weight of progress gained on rivals")
    p.add_argument("--button-entropy", type=float, default=0.3, help="target randomness of the button choice")
    p.add_argument("--lr-actor", type=float, default=0, help="actor learning rate, 0 = same as --lr")
    p.add_argument("--alpha-max", type=float, default=2.7, help="ceiling for the entropy bonus weights")
    p.add_argument("--place-weight", type=float, default=0.0, help="pro_race: reward for running near the front")
    p.add_argument("--track", default="lighthouse", help="pro tasks: which map")
    p.add_argument("--difficulty", type=int, default=2, help="pro_race: level of the game AI, 2 hard, 3 best")
    p.add_argument("--driver", help="pro_fire: trained model that drives and is never changed")
    p.add_argument("--hit-bonus", type=float, default=0.0, help="pro_fire: reward per rival blown up by our shot")
    p.add_argument("--miss-cost", type=float, default=0.0, help="pro_fire: reward taken at every weapon shot")
    p.add_argument("--pickup-bonus", type=float, default=0.0, help="pro_race: reward for picking up an item")
    p.add_argument("--nitro-bonus", type=float, default=0.0, help="pro_race: reward per unit of nitro collected")
    p.add_argument("--skip-empty", action="store_true", help="pro_fire: decide only while holding an item")
    p.add_argument("--pace", type=float, nargs=2, help="pro_fire: range of the driver's throttle scale per race")
    p.add_argument("--best-by", help="eval column that picks best.pt, default lead or distance")
    p.add_argument("--drive-weight", type=float, default=1.0, help="pro_fire: share of the driving reward kept")
    p.add_argument("--karts", type=int, default=2, help="pro_fire: karts in the race, ours included")
    p.add_argument("--shooter", help="pro_race: trained pro_fire model that decides item use; we only drive")
    p.add_argument("--shooter-sample", action="store_true", help="draw the shooter's choice from its odds")
    p.add_argument("--init", help="checkpoint of a trained driver to start from")
    p.add_argument("--aim", help="pro_race: hit model file that decides item use (AimEnv); we only drive")
    p.add_argument("--aim-config", default="", help="AimEnv settings, name=value,name=value")
    p.add_argument("--resume", help="learner.pt of the same kind of run: continue it (replay starts empty)")
    p.add_argument("--freeze-drive", action="store_true", help="steering/throttle stay as in --init")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--actors", type=int, default=6)
    p.add_argument("--hours", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=20_000_000)
    p.add_argument("--batch", type=int, default=0)
    p.add_argument("--ratio", type=float, default=0.25, help="max gradient updates per env step")
    p.add_argument("--buffer", type=int, default=0)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--nstep", type=int, default=5)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--eval-every", type=float, default=240, help="seconds")
    p.add_argument("--eval-episodes", type=int, default=16)
    return p


def mlp(i, o, h):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class Encoder(nn.Module):
    """Camera only: picture (plus fading picture) -> 256 numbers."""

    def __init__(self, channels, out=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 2), nn.ReLU(), nn.Conv2d(64, 64, 3, 2), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            n = self.conv(torch.zeros(1, channels, 144, 256)).shape[1]
        self.head = nn.Sequential(nn.Linear(n, out), nn.LayerNorm(out), nn.Tanh())

    def forward(self, x):
        return self.head(self.conv(x.float() / 255 - 0.5))


def input_size(cfg):
    frames = 2 if cfg["memory"] == "fade" else 1
    if cfg["obs"] == "camera":
        return 3 * frames
    return cfg.get("state_dim", STATE_DIM) * frames


class Policy(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        camera = cfg["obs"] == "camera"
        self.encoder = Encoder(input_size(cfg)) if camera else nn.Identity()
        n = 256 if camera else input_size(cfg)
        h = cfg["hidden"]
        self.body = nn.Sequential(nn.Linear(n, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.cont = nn.Linear(h, 4)   # mean and log-std of steer and acceleration
        self.n_choices = cfg.get("n_choices", 4)
        self.disc = nn.Linear(h, self.n_choices)   # which button combination
        self.items = cfg["items"]
        if cfg.get("task") in ("solo", "pro_solo", "pro_race", "pro_fire"):  # start by mostly pressing nothing
            with torch.no_grad():
                self.disc.weight.mul_(0.01)
                self.disc.bias.copy_(torch.tensor([0.7] + [0.3 / (self.n_choices - 1)] * (self.n_choices - 1)).log())
        self.frozen = None
        if cfg["freeze_drive"]:
            self.frozen = nn.ModuleDict({"body": copy.deepcopy(self.body), "cont": nn.Linear(h, 4)})
            self.frozen.requires_grad_(False)

    def forward(self, x, detach_encoder=False, deterministic=False):
        """Returns continuous action, its log-prob, item probabilities and log-probabilities."""
        z = self.encoder(x)
        if detach_encoder:
            z = z.detach()
        f = self.body(z)
        logits = self.disc(f)
        if not self.items:
            logits = logits.masked_fill(torch.arange(self.n_choices, device=x.device) > 0, -1e9)
        logd = F.log_softmax(logits, -1)
        if self.frozen is not None:
            a = torch.tanh(self.frozen["cont"](self.frozen["body"](z))[:, :2])
            return a, torch.zeros(len(x), device=x.device), logd.exp(), logd
        mu, log_std = self.cont(f).chunk(2, 1)
        std = log_std.clamp(-5, 2).exp()
        raw = mu if deterministic else mu + std * torch.randn_like(mu)
        logp = (-0.5 * ((raw - mu) / std) ** 2 - std.log() - 0.5 * math.log(2 * math.pi)
                - 2 * (math.log(2) - raw - F.softplus(-2 * raw))).sum(1)
        return torch.tanh(raw), logp, logd.exp(), logd


class Critic(nn.Module):
    """Two Q networks; each gives one value per item combination."""

    def __init__(self, cfg, encoder):
        super().__init__()
        self.encoder = encoder
        n = 256 if cfg["obs"] == "camera" else input_size(cfg)
        self.q1 = mlp(n + 2, cfg.get("n_choices", 4), cfg["hidden"])
        self.q2 = mlp(n + 2, cfg.get("n_choices", 4), cfg["hidden"])

    def forward(self, z, a):
        x = torch.cat([z, a], 1)
        return self.q1(x), self.q2(x)


class Fader:
    """Fading memory: what the network gets is [now, fading average of the past]."""

    def __init__(self, cfg):
        self.on, self.d = cfg["memory"] == "fade", cfg["decay"]

    def __call__(self, o, first=False):
        if not self.on:
            return o
        if first:
            self.m = o.astype(np.float32).copy()
        else:
            self.m = self.d * self.m + (1 - self.d) * o
        return np.concatenate([o, self.m.astype(o.dtype)])


def make_env(cfg, seed):
    from env import CameraEnv, StateEnv
    if cfg.get("task") == "pro_fire":
        from env_pro import FireEnv
        return FireEnv(cfg["driver"], kart=cfg["kart"], seed=seed, difficulty=cfg["difficulty"],
                       lead_weight=cfg["lead_weight"], track=cfg["track"], karts=cfg["karts"],
                       hit_bonus=cfg["hit_bonus"], drive_weight=cfg.get("drive_weight", 1.0),
                       miss_cost=cfg.get("miss_cost", 0.0), skip_empty=cfg.get("skip_empty", False), pace=cfg.get("pace"))
    if cfg.get("aim"):
        from aim_env import AimEnv
        settings = {k: float(v) for k, v in (item.split("=") for item in cfg["aim_config"].split(",") if item)}
        return AimEnv(cfg["aim"], **settings, reward=cfg["reward"], kart=cfg["kart"], seed=seed,
                      difficulty=cfg["difficulty"], lead_weight=cfg["lead_weight"], track=cfg["track"],
                      hit_bonus=cfg["hit_bonus"], pickup_bonus=cfg["pickup_bonus"], nitro_bonus=cfg["nitro_bonus"],
                      any_kart=cfg["any_kart"])
    if cfg.get("shooter"):
        from env_pro import ShooterEnv
        return ShooterEnv(cfg["shooter"], sample=cfg["shooter_sample"], reward=cfg["reward"], kart=cfg["kart"], seed=seed,
                          difficulty=cfg["difficulty"], lead_weight=cfg["lead_weight"], track=cfg["track"],
                          hit_bonus=cfg.get("hit_bonus", 0.0), pickup_bonus=cfg.get("pickup_bonus", 0.0),
                          nitro_bonus=cfg.get("nitro_bonus", 0.0))
    if cfg.get("task", "").startswith("pro_"):
        from env_pro import ProEnv
        return ProEnv(task=cfg["task"], reward=cfg["reward"], kart=cfg["kart"], seed=seed,
                      difficulty=cfg.get("difficulty", 2),
                      free_boost=cfg.get("free_boost", False), lead_weight=cfg.get("lead_weight", 0.5),
                      track=cfg.get("track", "lighthouse"),
                      place_weight=cfg.get("place_weight", 0.0), any_kart=cfg.get("any_kart", False))
    cls = CameraEnv if cfg["obs"] == "camera" else StateEnv
    if cfg["obs"] == "state":
        return cls(items=cfg["items"], seed=seed, task=cfg.get("task", "race"),
                   reward=cfg.get("reward", "plain"))
    return cls(items=cfg["items"], seed=seed)


@torch.no_grad()
def act(policy, x, deterministic):
    a, _, p, _ = policy(torch.from_numpy(x)[None], deterministic=deterministic)
    combo = int(p.argmax()) if deterministic else int(torch.multinomial(p[0], 1))
    return np.array([a[0, 0], a[0, 1], combo], np.float32)


def actor_process(rank, cfg, shared, version, steps, out, stop):
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"] * 1000 + rank)
    rng = np.random.default_rng(cfg["seed"] * 1000 + rank)
    env = make_env(cfg, cfg["seed"] * 1000 + rank)
    policy, fader = Policy(cfg), Fader(cfg)
    policy.load_state_dict(shared.state_dict())
    seen, n, gamma = version.value, cfg["nstep"], cfg["gamma"]
    while not stop.is_set():
        x = fader(env.reset(), first=True)
        X, A, R, term = [x], [], [], False
        done, steer = False, 0.0
        while not done and not stop.is_set():
            if len(A) % 50 == 0 and version.value != seen:
                seen = version.value
                policy.load_state_dict(shared.state_dict())
            if steps.value < cfg["warmup"] and not (cfg["init"] or cfg["resume"] or cfg.get("init_policy")):  # random, mostly forward
                steer = float(np.clip(0.9 * steer + rng.normal(0, 0.3), -1, 1))
                n = cfg.get("n_choices", 4)
                button = 0 if cfg.get("task", "race") == "race" else int(
                    rng.choice(n, p=[0.7] + [0.3 / (n - 1)] * (n - 1)))
                a = np.array([steer, rng.uniform(-0.2, 1), button], np.float32)
            else:
                a = act(policy, x, False)
            o, r, term, done, info = env.step(a)
            x = fader(o)
            X.append(x)
            A.append(a)
            R.append(r)
            with steps.get_lock():
                steps.value += 1
        if not done:
            break
        T = len(A)
        ret, off, disc = np.zeros(T, np.float32), np.zeros(T, np.int64), np.zeros(T, np.float32)
        for t in range(T):  # n-step returns; running out of time is not a real ending
            k = min(n, T - t)
            ret[t] = sum(gamma ** i * R[t + i] for i in range(k))
            off[t] = k
            # skip_empty: the last state is empty-handed, a kind the critic never learns, so do not
            # bootstrap from it (doing so blew training up)
            ends = term or cfg.get("skip_empty")
            disc[t] = 0.0 if ends and t + k == T else gamma ** k
        info = {**info, "return": float(sum(R))}  # total reward of this training episode
        pack = (np.stack(X), np.stack(A), ret, off, disc, info)
        while not stop.is_set():
            try:
                out.put(pack, timeout=1)
                break
            except queue.Full:
                pass


def run_episodes(policy, cfg, env, seeds, deterministic=True):
    fader, rows = Fader(cfg), []
    for s in seeds:
        x, done, total = fader(env.reset(seed=s), first=True), False, 0.0
        while not done:
            o, r, _, done, info = env.step(act(policy, x, deterministic))
            x = fader(o)
            total += r
        rows.append({**info, "return": total})
    return {k: round(float(np.mean([r[k] for r in rows])), 2) for k in rows[0]}


def eval_process(cfg, shared, steps, finish, out_dir):
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"] + 7)
    env = make_env(cfg, 0)
    policy = Policy(cfg)
    log = open(out_dir / "eval.jsonl", "a")
    best = -1e18
    key = "lead" if cfg.get("task") in ("pro_race", "pro_fire") or (cfg["items"] and cfg.get("task", "race") == "race") else "distance"
    key = cfg.get("best_by") or key
    while True:
        last = finish.wait(cfg["eval_every"])
        policy.load_state_dict(shared.state_dict())
        at = steps.value
        n = cfg["eval_episodes"] * (4 if last else 1)
        res = run_episodes(policy, cfg, env, range(10_000, 10_000 + n))
        row = {"step": at, "time": round(time.time()), "episodes": n, **res}
        if cfg["items"]:  # also with item choices drawn at random from the learned odds
            row["sampled"] = run_episodes(policy, cfg, env, range(10_000, 10_000 + n), False)
        log.write(json.dumps(row) + "\n")
        log.flush()
        ck = {"cfg": cfg, "policy": policy.state_dict(), "step": at, "eval": row}
        torch.save(ck, out_dir / "last.pt")
        if res[key] > best:
            best = res[key]
            torch.save(ck, out_dir / "best.pt")
        if last:
            (out_dir / "final.json").write_text(json.dumps({"final": row, "best_" + key: best}, indent=1))
            return


def shift(x, pad=4):
    """Random small shift of camera pictures (data augmentation, as in DrQ)."""
    b, c, h, w = x.shape
    x = F.pad(x.float(), (pad,) * 4, "replicate")
    dy = torch.randint(0, 2 * pad + 1, (b,), device=x.device)
    dx = torch.randint(0, 2 * pad + 1, (b,), device=x.device)
    iy = (dy[:, None] + torch.arange(h, device=x.device))[:, None, :, None].expand(b, c, h, w + 2 * pad)
    ix = (dx[:, None] + torch.arange(w, device=x.device))[:, None, None, :].expand(b, c, h, w)
    return x.gather(2, iy).gather(3, ix)


def widen(state, cfg):
    """Make room for new inputs in a network trained without them. Their weights start at zero, so
    the network behaves exactly as before until training moves them."""
    want = input_size(cfg)
    for key, weight in list(state.items()):
        actor_first = key == "body.0.weight"
        critic_first = key in ("q1.0.weight", "q2.0.weight")  # state inputs, then 2 action inputs
        if not (actor_first or critic_first):
            continue
        have = weight.shape[1] - (2 if critic_first else 0)
        if have < want:
            zeros = weight.new_zeros(len(weight), want - have)
            state[key] = torch.cat([weight[:, :have], zeros, weight[:, have:]], 1)
    return state


def learn(cfg):
    out = HERE / "runs" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4 if cfg["obs"] == "camera" else 2)
    torch.manual_seed(cfg["seed"])
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.9 if cfg["obs"] == "camera" else 0.25)
    camera = cfg["obs"] == "camera"
    init = torch.load(cfg["init"], weights_only=False) if cfg["init"] else None

    actor = Policy(cfg)
    critic = Critic(cfg, actor.encoder)
    if init:
        old = {k: v for k, v in init["policy"].items() if not k.startswith(("disc", "frozen"))}
        actor.load_state_dict(old, strict=False)
        with torch.no_grad():  # start by mostly not pressing item buttons
            actor.disc.weight.zero_()
            actor.disc.bias.copy_(torch.tensor([0.7, 0.1, 0.1, 0.1]).log())
        if actor.frozen is not None:
            actor.frozen["body"].load_state_dict(actor.body.state_dict())
            actor.frozen["cont"].load_state_dict(actor.cont.state_dict())
        critic.load_state_dict(init["critic"])
        with torch.no_grad():  # every item combination starts from the driver's value
            for q in (critic.q1, critic.q2):
                q[-1].weight[1:] = q[-1].weight[0]
                q[-1].bias[1:] = q[-1].bias[0]
    old = torch.load(cfg["resume"], weights_only=False) if cfg["resume"] else None
    if old:
        actor.load_state_dict(widen(old["policy"], cfg))
        critic.load_state_dict(widen(old["critic"], cfg))
    if cfg["init_policy"]:
        actor.load_state_dict(widen(torch.load(cfg["init_policy"], weights_only=False, map_location="cpu")["policy"], cfg))
    actor.to(dev)
    critic.to(dev)
    target = copy.deepcopy(critic)
    actor_params = [p for n, p in actor.named_parameters() if not n.startswith(("encoder", "frozen"))]
    aopt = torch.optim.Adam(actor_params, lr=cfg["lr_actor"] or cfg["lr"], fused=True)
    copt = torch.optim.Adam(critic.parameters(), lr=cfg["lr"], fused=True)
    start_from = old or init
    log_ac = torch.tensor(math.log(min(start_from["alpha"] if start_from else 0.01 if cfg["init_policy"] else 0.1,
                                       cfg["alpha_max"])), device=dev, requires_grad=True)
    log_ad = torch.tensor(math.log(min(old.get("alpha_items", 0.015) if old else 0.05, cfg["alpha_max"])),
                          device=dev, requires_grad=True)
    alopt = torch.optim.Adam([log_ac, log_ad], lr=3e-4)
    disc_target = cfg["button_entropy"] * math.log(cfg.get("n_choices", 4))
    # pro_fire has no steering to learn: the critic must not see the unused continuous actions, otherwise
    # the actor chases its errors on them and training blows up
    steers = cfg.get("task") != "pro_fire"

    shared = Policy(cfg)
    shared.load_state_dict({k: v.cpu() for k, v in actor.state_dict().items()})
    shared.share_memory()
    ctx = mp.get_context("spawn")
    version, steps = ctx.Value("l", 0), ctx.Value("l", 0)
    data, stop, finish = ctx.Queue(maxsize=2 * cfg["actors"]), ctx.Event(), ctx.Event()
    actors = [ctx.Process(target=actor_process, args=(i, cfg, shared, version, steps, data, stop), daemon=True)
              for i in range(cfg["actors"])]
    judge = ctx.Process(target=eval_process, args=(cfg, shared, steps, finish, out))
    for p in actors + [judge]:
        p.start()

    cap = cfg["buffer"]
    store = dev  # replay lives on the GPU, so sampling costs nothing
    kind = torch.uint8 if camera else torch.float32
    shape = (input_size(cfg), 144, 256) if camera else (input_size(cfg),)
    X = torch.zeros((cap, *shape), dtype=kind, device=store)
    A = torch.zeros((cap, 3), device=dev)
    R, D = torch.zeros(cap, device=dev), torch.zeros(cap, device=dev)
    OFF = torch.zeros(cap, dtype=torch.long)
    valid = np.zeros(cap, bool)
    rng = np.random.default_rng(cfg["seed"])
    head = filled = updates = 0
    recent = deque(maxlen=30)
    start = last_log = last_snap = time.time()
    losses = {}
    log = open(out / "log.jsonl", "a")
    episodes = open(out / "episodes.jsonl", "a")
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    def snapshot():
        with torch.no_grad():
            for k, v in shared.state_dict().items():
                v.copy_(actor.state_dict()[k])
        version.value += 1

    while time.time() - start < cfg["hours"] * 3600 and steps.value < cfg["steps"]:
        got = 0
        while got < 20:
            try:
                x, a, ret, off, disc, info = data.get_nowait()
            except queue.Empty:
                break
            got += 1
            L, T = len(x), len(a)
            idx = (head + np.arange(L)) % cap
            ti = torch.from_numpy(idx)
            X[ti.to(store)] = torch.from_numpy(x).to(store)
            tj = ti[:T].to(dev)
            A[tj] = torch.from_numpy(a).to(dev)
            R[tj] = torch.from_numpy(ret).to(dev)
            D[tj] = torch.from_numpy(disc).to(dev)
            OFF[ti[:T]] = torch.from_numpy(off)
            valid[idx[:T]], valid[idx[T:]] = True, False
            head, filled = (head + L) % cap, min(filled + L, cap)
            recent.append(info)
            # every training episode, for reward curves
            episodes.write(json.dumps({"step": steps.value, "minutes": round((time.time() - start) / 60, 3),
                                       **{k: round(float(v), 3) for k, v in info.items()}}) + "\n")
            episodes.flush()

        ready = filled >= cfg["warmup"] if not init else filled >= cfg["warmup"] // 2
        if ready and updates < cfg["ratio"] * steps.value:
            j = rng.integers(0, filled, int(cfg["batch"] * 1.05) + 8)
            j = torch.from_numpy(j[valid[j]][:cfg["batch"]])
            k = (j + OFF[j]) % cap
            s, s2 = X[j.to(store)].to(dev), X[k.to(store)].to(dev)
            if camera:
                s, s2 = shift(s), shift(s2)
            jd = j.to(dev)
            ac, ad, ret, disc = A[jd, :2], A[jd, 2].long(), R[jd], D[jd]
            alpha_c, alpha_d = log_ac.exp().detach(), log_ad.exp().detach()
            with torch.no_grad():
                a2, logp2, p2, logd2 = actor(s2)
                if not steers:
                    ac, a2, logp2 = ac * 0, a2 * 0, logp2 * 0
                q1, q2 = target(target.encoder(s2), a2)
                v = (p2 * (torch.min(q1, q2) - alpha_d * logd2)).sum(1) - alpha_c * logp2
                y = ret + disc * v
            z = critic.encoder(s)
            q1, q2 = critic(z, ac)
            pick = ad[:, None]
            closs = F.mse_loss(q1.gather(1, pick)[:, 0], y) + F.mse_loss(q2.gather(1, pick)[:, 0], y)
            copt.zero_grad(set_to_none=True)
            closs.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 20.0)
            copt.step()

            learn_actor = updates >= cfg["actor_delay"]
            critic.requires_grad_(False)
            pa, logp, p, logd = actor(s, detach_encoder=True)
            if not steers:
                pa, logp = pa * 0, logp * 0
            q1, q2 = critic(z.detach(), pa)
            q = torch.min(q1, q2)
            aloss = (alpha_c * logp - (p * (q - alpha_d * logd)).sum(1)).mean()
            if learn_actor:
                aopt.zero_grad(set_to_none=True)
                aloss.backward()
                nn.utils.clip_grad_norm_(actor_params, 20.0)
                aopt.step()
            critic.requires_grad_(True)

            temp = torch.zeros((), device=dev)
            if steers and not cfg["freeze_drive"]:
                temp = temp - log_ac * (logp.detach() - 2.0).mean()
            if cfg["items"]:
                entropy = -(p.detach() * logd.detach()).sum(1).mean()
                temp = temp + log_ad * (entropy - disc_target)
            if temp.requires_grad and learn_actor:
                alopt.zero_grad(set_to_none=True)
                temp.backward()
                alopt.step()
                with torch.no_grad():
                    top = math.log(cfg["alpha_max"])
                    log_ac.clamp_(-9, min(1, top))
                    log_ad.clamp_(-9, min(0, top))
            with torch.no_grad():
                torch._foreach_lerp_(list(target.parameters()), list(critic.parameters()), cfg["tau"])
            updates += 1
            if updates % 100 == 0:
                snapshot()
            if updates % 500 == 0:
                losses = {"critic_loss": float(closs.detach()), "q": float(q.mean().detach()),
                          "item_probs": [round(v, 3) for v in p.mean(0).tolist()]}
        elif not got:
            time.sleep(0.01)

        if cfg["snap_every"] and time.time() - last_snap > cfg["snap_every"]:
            last_snap = time.time()
            (out / "snaps").mkdir(exist_ok=True)
            torch.save({"cfg": cfg, "policy": actor.state_dict(), "step": steps.value},
                       out / "snaps" / f"s{int(last_snap - start):05d}.pt")
        if time.time() - last_log > 60:
            last_log = time.time()
            row = {"minutes": round((last_log - start) / 60, 1), "step": steps.value, "updates": updates,
                   **({k: round(float(np.mean([r[k] for r in recent])), 2) for k in recent[0]} if recent else {}),
                   "alpha": round(float(log_ac.exp()), 4), "alpha_items": round(float(log_ad.exp()), 4),
                   **losses, "actors_alive": sum(p.is_alive() for p in actors)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            torch.save({"cfg": cfg, "policy": actor.state_dict(), "critic": critic.state_dict(),
                        "alpha": float(log_ac.exp()), "alpha_items": float(log_ad.exp()), "step": steps.value}, out / "learner.pt")
            if row["actors_alive"] == 0 or not judge.is_alive():
                log.write(json.dumps({"error": "a worker process died"}) + "\n")
                break

    snapshot()
    torch.save({"cfg": cfg, "policy": actor.state_dict(), "critic": critic.state_dict(),
                "alpha": float(log_ac.exp()), "alpha_items": float(log_ad.exp()), "step": steps.value}, out / "learner.pt")
    stop.set()
    finish.set()
    judge.join(timeout=900)
    for p in actors:
        p.join(timeout=20)
        if p.is_alive():
            p.kill()
    if judge.is_alive():
        judge.kill()
    # a driver checkpoint that later item training can start from
    if (out / "best.pt").exists():
        end = torch.load(out / "learner.pt", weights_only=False)
        best = torch.load(out / "best.pt", weights_only=False)
        best.update(critic=end["critic"], alpha=end["alpha"])
        torch.save(best, out / "best.pt")
    print("DONE", cfg["name"], "steps", steps.value, "updates", updates, flush=True)
    os._exit(0 if (out / "final.json").exists() else 1)


if __name__ == "__main__":
    cfg = vars(parser().parse_args())
    camera = cfg["obs"] == "camera"
    cfg["batch"] = cfg["batch"] or (128 if camera else 512)
    cfg["buffer"] = cfg["buffer"] or (60_000 if camera else 1_000_000)
    cfg["warmup"] = cfg["warmup"] or (8_000 if camera else 30_000)
    if cfg["task"] == "solo":
        from env import SOLO_EXTRA
        cfg["items"], cfg["state_dim"] = True, STATE_DIM + SOLO_EXTRA  # items: buttons unlocked
    if cfg["task"].startswith("pro_"):
        from env_pro import PRO_DIM
        from karts import KART_DIM
        cfg.update(items=True, state_dim=PRO_DIM + (KART_DIM if cfg["any_kart"] else 0), n_choices=2 if cfg["task"] == "pro_fire" else 8,
                   gamma=max(cfg["gamma"], 0.997))
    learn(cfg)
