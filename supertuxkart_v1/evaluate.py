"""Evaluate a trained driver, or the game's own AI, over a fixed list of seeds.

    python evaluate.py race --track ravenbridge_mansion --driver weights/ravenbridge_driver.pt --out results/x.json
    python evaluate.py race --track ravenbridge_mansion --ai --out results/ai.json
    python evaluate.py solo --track ravenbridge_mansion --driver weights/ravenbridge_driver.pt --out results/solo.json
    python evaluate.py report results/*.json

race: our kart against four game AI karts (--level 0 to 3), one 90 s race per seed.
--ai puts the game's AI in our seat (same kart). --aim lets the hit model decide when to fire.
solo: 90 s alone on the track.
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

# thresholds of the hit model, and the two extra settings that make it wait for rivals
FIRE = dict(threshold=0.35, late_threshold=0.15, bowl_threshold=0.15, late_bowl_threshold=0.07,
            swat_threshold=0.12, late_swat_threshold=0.05)
WAIT = dict(wait_speed=20.0, chase_lead=25.0)


def one_race(env, policy, seed):
    import torch
    x, done, info = env.reset(seed=seed), False, {}
    u = env.env.unwrapped
    me, rows = u.kart_ix, []
    while not done:
        action = [0, 0, 0]
        if policy:
            with torch.no_grad():
                steer, _, odds, _ = policy(torch.from_numpy(x)[None], deterministic=True)
            action = [float(steer[0, 0]), float(steer[0, 1]), int(odds[0].argmax())]
        x, _, _, done, info = env.step(action)
        u = env.env.unwrapped
        kart = u.world.karts[me]
        distance = [float(k.overall_distance) for k in u.world.karts]
        ahead = distance[me] - max((d for i, d in enumerate(distance) if i != me), default=distance[me])   # solo: 0
        rows.append([float(kart.position), float(kart.is_on_road), float(np.linalg.norm(kart.velocity)),
                     float(u.progress[me] - u.last_progress[me]), float(kart.jumping), ahead])
    place, road, speed, progress, jump, gap = np.array(rows).T
    side = np.sign(np.where(np.abs(gap) < 3, 0, gap))
    side = side[side != 0]
    result = dict(seed=seed, off_road_share=float(1 - road.mean()), speed=float(speed.mean()),
                  progress=float(progress.sum()), jump_steps=int(jump.sum()))
    if env.race:
        result.update(final_place=int(place[-1]), final_gap=float(gap[-1]), close_share=float((np.abs(gap) < 30).mean()),
                      lead_changes=int((np.diff(side) != 0).sum()) if len(side) > 1 else 0)
        for key in ("hits", "hit_credit", "got_hit", "shots", "swats", "swatter_uses", "weapon_wait"):
            result[key] = info.get(key)
    return result


def worker(job):
    args, seed = job   # a fresh process per race: the game carries state from one race into the next
    import torch

    from train import Policy
    torch.set_num_threads(1)
    policy, any_kart = None, False
    if not args.ai:
        data = torch.load(args.driver, weights_only=False, map_location="cpu")
        policy = Policy(data["cfg"])
        policy.load_state_dict(data["policy"])
        any_kart = data["cfg"].get("any_kart", False)
    common = dict(reward="squared", track=args.track)
    if args.mode == "solo":
        from env_pro import ProEnv
        env = ProEnv(task="pro_solo", **common)
        if args.ai:
            env.env.unwrapped.agent.use_ai = env.ai = True
    elif args.aim and not args.ai:
        from aim_env import AimEnv
        env = AimEnv(args.aim, **FIRE, **(WAIT if args.wait else {}), difficulty=args.level, any_kart=any_kart, **common)
    else:
        from env_pro import ProEnv
        env = ProEnv(task="pro_race", ai=args.ai, difficulty=args.level, **common)
    return one_race(env, policy, seed)


def report(files):
    print(f"{'run':32} {'n':>4} {'wins':>5} {'place':>5} {'hits':>5} {'metres':>6} {'off road':>8} {'lead ch':>7} {'close':>5} {'wait s':>6}")
    for f in files:
        data = json.loads(Path(f).read_text())
        rows = data["races"]
        mean = lambda key: np.mean([r[key] for r in rows if r.get(key) is not None]) if key in rows[0] else float("nan")
        wins = np.mean([r["final_place"] == 1 for r in rows]) if "final_place" in rows[0] else float("nan")
        print(f"{Path(f).stem:32} {len(rows):4} {wins:5.0%} {mean('final_place'):5.2f} {mean('hits'):5.2f} "
              f"{mean('progress'):6.0f} {mean('off_road_share'):8.0%} {mean('lead_changes'):7.1f} {mean('close_share'):5.0%} "
              f"{mean('weapon_wait'):6.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode in ("race", "solo"):
        s = sub.add_parser(mode)
        s.add_argument("--track", required=True)
        s.add_argument("--driver", help="trained driver (.pt)")
        s.add_argument("--ai", action="store_true", help="the game's AI drives our kart")
        s.add_argument("--seeds", type=int, nargs=2, default=[80000, 80240] if mode == "race" else [90000, 90020])
        s.add_argument("--procs", type=int, default=4)
        s.add_argument("--out", required=True)
        if mode == "race":
            s.add_argument("--level", type=int, default=3, help="AI level, 3 is the strongest")
            s.add_argument("--aim", help="hit model (.pt); without it the driver decides when to fire")
            s.add_argument("--wait", action="store_true", help="with --aim: wait for rivals before firing")
    sub.add_parser("report").add_argument("files", nargs="+")
    args = p.parse_args()
    if args.mode == "report":
        report(args.files)
    else:
        if not args.ai and not args.driver:
            p.error("give --driver or --ai")
        jobs = [(args, seed) for seed in range(*args.seeds)]
        with mp.get_context("spawn").Pool(args.procs, maxtasksperchild=1) as pool:
            rows = pool.map(worker, jobs, chunksize=1)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"args": vars(args), "races": rows}))
        report([args.out])
