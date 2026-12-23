"""Collect (situation at a shot or swatter swing, did it hit) pairs from every kart, until --hours is over.

Our seat is driven by the map's driver at a random pace and fires held weapons at random moments;
the other karts are the game AI. Saves a file every --save-every races.

    python collect.py --worker 0 --hours 3
"""
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--worker", type=int, required=True)
parser.add_argument("--hours", type=float, default=3.0)
parser.add_argument("--out", default="shots")
parser.add_argument("--save-every", type=int, default=5)
args = parser.parse_args()

import time

import numpy as np
import torch

from aim import TrackLine, features
from env_pro import ProEnv
from hits import SWATTER, SWATTING, WEAPONS, WINDOW, HitCredit, HitDetector, SwatDetector
from train import Policy

AIMED = (*WEAPONS, SWATTER)
SWING = 300  # upper limit on one swing, steps
torch.set_num_threads(1)
track, driver_name = [("messy-pond", "pond"), ("ravenbridge_mansion", "ravenbridge")][args.worker % 2]
data = torch.load(Path(__file__).parent / f"weights/{driver_name}_driver.pt", weights_only=False, map_location="cpu")
driver = Policy(data["cfg"])
driver.load_state_dict(data["policy"])
env = ProEnv(task="pro_race", reward="squared", track=track, difficulty=2 + args.worker // 2 % 2)
rng = np.random.default_rng(1000 + args.worker)
out = Path(args.out)
out.mkdir(exist_ok=True)
rows, start, race = [], time.time(), 0

while time.time() - start < args.hours * 3600:
    seed = int(rng.integers(2 ** 30))
    state, done, pressed = env.reset(seed=seed), False, False
    pace, fire_chance = rng.uniform(0.6, 1.0), rng.choice([0.01, 0.03, 0.1, 0.4])
    u = env.env.unwrapped
    line, me = TrackLine(u.track), u.kart_ix
    detector, swat_detector = HitDetector(), SwatDetector()
    swings = {}  # kart -> [step of the swing, features, karts swatted, swatter seen in the hand]
    credits = [HitCredit(i, WINDOW) for i in range(len(u.world.karts))]
    pending, step = {}, 0  # kart -> [step of the shot, features, share]
    while not done:
        karts = u.world.karts
        before = [(int(k.powerup.type), k.powerup.num) for k in karts]
        seen = {i: features(karts, line, i) for i, (kind, count) in enumerate(before) if count and kind in AIMED}
        with torch.no_grad():
            steer, _, odds, _ = driver(torch.from_numpy(state)[None], deterministic=True)
        combo = int(odds[0].argmax()) % 4  # the driver keeps steering, nitro and drift
        kind, count = before[me]
        near, nearest = min((np.linalg.norm(np.subtract(k.location, karts[me].location)), i) for i, k in enumerate(karts) if i != me)
        behind = karts[nearest].overall_distance < karts[me].overall_distance
        eager = fire_chance if near < 25 else fire_chance * 0.15  # shots with nobody near teach little
        want = bool(count) and (kind not in AIMED or rng.random() < eager)
        pressed = want and not pressed
        backward = 0  # braking while firing changes nothing (checked on 12874 shots)
        state, _, _, done, _ = env.step([float(steer[0, 0]), (float(steer[0, 1]) + 1) * pace - 1, combo + 4 * pressed, backward])
        step += 1
        karts = u.world.karts
        blown = detector.step({i: (k.location, k.velocity) for i, k in enumerate(karts)})
        used = [i for i in seen
                if karts[i].powerup.num < before[i][1] and (karts[i].powerup.num == 0 or int(karts[i].powerup.type) == before[i][0])
                and (i != me or pressed)]
        shooters = [i for i in used if before[i][0] in WEAPONS]
        for i in (i for i in used if before[i][0] == SWATTER):
            if i in swings:
                rows.append((swings[i][1], swings[i][2], i == me, race, seed, False))
            swings[i] = [step, seen[i], 0.0, False]
        for holder, _ in swat_detector.step({i: (k.location, k.velocity, int(k.attachment.type.value)) for i, k in enumerate(karts)}):
            if holder in swings:
                swings[holder][2] += 1.0  # one swing can swat several karts
        ended = []  # a swing lasts as long as the swatter stays active
        for i, swing in swings.items():
            active = int(karts[i].attachment.type.value) == SWATTING
            if done or (swing[3] and not active) or (not swing[3] and step - swing[0] > 10) or step - swing[0] > SWING:
                ended.append(i)
            swing[3] = swing[3] or active
        for i in ended:
            rows.append((swings[i][1], swings[i][2], i == me, race, seed, False))
            del swings[i]
        for i in shooters:
            if i in pending:
                rows.append((pending[i][1], pending[i][2], i == me, race, seed, pending[i][3]))
            pending[i] = [step, seen[i], 0.0, bool(i == me and backward)]
        for i, credit in enumerate(credits):
            share = credit.step(step, shooters, blown)
            if share and i in pending:
                pending[i][2] = share
        for i in [i for i, p in pending.items() if step - p[0] > WINDOW or done]:
            rows.append((pending[i][1], pending[i][2], i == me, race, seed, pending[i][3]))
            del pending[i]
    race += 1
    if race % args.save_every == 0 and rows:
        x, y, ours, races, seeds, back = zip(*rows)
        np.savez(out / f"v2_w{args.worker:02d}_{race:05d}.npz", x=np.stack(x), y=np.float32(y), ours=np.array(ours),
                 seed=np.array(seeds), back=np.array(back), track=np.full(len(y), args.worker % 2))
        print(f"races {race} shots {len(y)} hit share {np.mean(y):.3f} ours {np.mean(ours):.2f}", flush=True)
        rows = []
import os

os._exit(0)
