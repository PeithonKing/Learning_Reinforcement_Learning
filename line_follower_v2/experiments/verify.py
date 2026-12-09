"""Check Sim against the original gym env, step by step, with random actions."""
import argparse
import os

os.environ["SDL_VIDEODRIVER"] = "dummy"
import numpy as np

from sim import Sim, ACTIONS, MAX_SPEED
import line_follower_v0  # noqa: F401  (path added by sim)
from line_follower_v0.envs.main import LineFollowerEnv as V0
from line_follower_v1.envs.main import LineFollowerEnv as V1

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("rows", type=int, nargs="?", default=4, help="rows of sensors (default 4)")
ROWS = ap.parse_args().rows
rng = np.random.default_rng(1)
bad = steps = 0
for track in ["square_orig", "square", "rounded_square_orig", "oval", "rounded_square"]:
    for cls in (V0, V1):
        for ep in range(12):
            direction, invert = int(rng.integers(2)), bool(rng.integers(2))
            env = cls(track=track, sensor_grid=(ROWS, 3), x_spacing=40, y_spacing=20,
                      hitbox=40, max_steps=200,
                      invert_waypoints=bool(direction), invert_colours=invert)
            o, _ = env.reset(seed=ep)
            start = int(np.random.default_rng(ep).integers(0, 99))
            sim = Sim(1, track, (ROWS, 3, 40, 20))
            sim.reset(start=np.array([start]), direction=np.array([direction]),
                      invert=np.array([invert]))
            bad += not np.array_equal(o.astype(np.float32), sim.obs()[0])
            done = False
            while not done:
                # mostly follow the sensors so coins get collected, sometimes random
                if cls is V0:
                    a = int(rng.integers(3)) if rng.random() < .3 else 1
                    speeds = np.array(ACTIONS["lf1"][a]) * MAX_SPEED
                else:
                    a = speeds = rng.uniform(0.5, 3, 2)
                o, r, _, done, _ = env.step(a)
                so, sr, sdone = sim.step(speeds[None].astype(float))
                steps += 1
                bad += not (np.array_equal(o.astype(np.float32), so[0]) and r == sr[0]
                            and done == sdone[0]
                            and np.allclose(env.car.position, sim.pos[0], atol=1e-6))
print(f"compared {steps} steps, mismatches: {bad}")
