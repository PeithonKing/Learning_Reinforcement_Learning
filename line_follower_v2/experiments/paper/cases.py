"""Replay final models on all 396 test drives; success per (direction, colour) case and driving stats.

    .venv/bin/python paper/cases.py GROUP [GROUP ...]   -> paper/data/cases.json (merged)
"""
import argparse, json, sys, re
from pathlib import Path
import numpy as np, torch
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
import train
from sim import MAX_SPEED

out = here / "data" / "cases.json"
data = json.loads(out.read_text()) if out.exists() else {}
torch.set_num_threads(1)
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("groups", nargs="+", help="run groups, e.g. B_sac_fade50")
for group in ap.parse_args().groups:
    for folder in sorted((here.parent / "runs").glob(group + "_s*")):
        if not re.fullmatch(re.escape(group) + r"_s\d+", folder.name) or not (folder / "final.pt").exists():
            continue
        ck = torch.load(folder / "final.pt", weights_only=False); cfg = ck["cfg"]
        if cfg["memory_mode"] in ("rnn", "gru"):
            continue
        sim0 = train.make_sim(cfg, 1, 0)
        actor = train.Actor(cfg, sim0.obs_dim); actor.load_state_dict(ck["state"]); actor.eval()
        c = dict(cfg, max_steps=10 ** 9)
        s, d, i = (g.ravel() for g in np.meshgrid(np.arange(99), [0, 1], [0, 1], indexing="ij"))
        sim = train.make_sim(c, len(s), 0); sim.reset(start=s, direction=d, invert=i.astype(bool))
        mem = train.Memory(sim.n, sim.obs_dim, c); mem.push(sim.obs(), mask=np.ones(sim.n, bool))
        am = train.ActMemory(sim.n, c); am.push(None, sim, mask=np.ones(sim.n, bool))
        R = np.zeros((600, sim.n)); A = np.zeros((600, sim.n, 2), np.float32)
        with torch.no_grad():
            for t in range(600):
                a = actor(torch.from_numpy(am.state(mem))).numpy(); A[t] = a
                obs, R[t], _ = sim.step(a * MAX_SPEED); mem.push(obs); am.push(a, sim)
        tot = R.sum(0); good = (R[-100:].sum(0) >= 30) & (tot >= sim.m * 2)
        steer = A[..., 1] - A[..., 0]            # right minus left wheel: + turns left
        flips = (np.diff(np.sign(steer), axis=0) != 0).sum(0) / 6  # per 100 steps
        rec = {"success": float(good.mean()), "coins_per_200": float(tot.mean() / 3),
               "cases": {f"dir{dd}_col{ii}": float(good[(d == dd) & (i == ii)].mean()) for dd in (0, 1) for ii in (0, 1)},
               "mean_speed": float(A.mean()), "mean_abs_steer": float(np.abs(steer).mean()),
               "steer_flips_per_100": float(flips.mean()),
               "first_coin_lost_median": float(np.median([np.max(np.nonzero(R[:, k])[0]) if R[:, k].any() else -1 for k in range(sim.n)]))}
        data[folder.name] = rec
        print(folder.name, round(rec["success"], 2), {k: round(v, 2) for k, v in rec["cases"].items()},
              "flips", round(rec["steer_flips_per_100"], 1), "speed", round(rec["mean_speed"], 2), flush=True)
out.write_text(json.dumps(data, indent=1))
