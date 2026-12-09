"""Video of a trained car, driven and drawn by the ORIGINAL gym env.

    .venv/bin/python render.py runs/<name>/final.pt out.mp4 [--dir 0|1] [--invert]
        [--start 5] [--steps 300] [--label text] [--show-memory]
"""
import argparse
import os
import subprocess

os.environ["SDL_VIDEODRIVER"] = "dummy"
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from sim import Sim, MAX_SPEED  # also puts the original envs on the path
from train import Actor, Memory
from line_follower_v0.envs.car import Car, Coins, to_pygame
from line_follower_v1.envs.main import LineFollowerEnv

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("out")
p.add_argument("--dir", type=int, default=0)
p.add_argument("--invert", action="store_true")
p.add_argument("--start", type=int, default=5)
p.add_argument("--steps", type=int, default=300)
p.add_argument("--label", default="")
p.add_argument("--show-memory", action="store_true")
a = p.parse_args()

torch.set_num_threads(1)
data = torch.load(a.ckpt, weights_only=False)
cfg = data["cfg"]
grid = (cfg["rows"], cfg["cols"])
env = LineFollowerEnv(render_mode="rgb_array", track=cfg["track"], sensor_grid=grid,
                      x_spacing=cfg["xs"], y_spacing=cfg["ys"], hitbox=40,
                      max_steps=10 ** 9, invert_waypoints=bool(a.dir),
                      invert_colours=a.invert)
env.reset(seed=0)
# same start rule as the env, but at a chosen waypoint
wp = env.waypoints
here, nxt = wp[a.start], wp[(a.start + 1) % len(wp)]
v = nxt - here
env.car = Car(sensor_grid=grid, position=to_pygame(here), angle=np.arctan2(-v[1], v[0]),
              x_spacing=cfg["xs"], y_spacing=cfg["ys"])
env.car_coins = Coins(np.roll(wp, -((a.start + 2) % len(wp)), axis=0), env.car, 40)

obs_dim = grid[0] * grid[1]
actor = Actor(cfg, obs_dim)
actor.load_state_dict(data["state"])
mem = Memory(1, obs_dim, cfg)
mem.push(env._get_obs()[None].astype(np.float32), mask=np.ones(1, bool))
points = Sim(1, cfg["track"], (cfg["rows"], cfg["cols"], cfg["xs"], cfg["ys"])).points
font = ImageFont.load_default(size=20)

ff = subprocess.Popen(
    ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "800x500",
     "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
     "-threads", "1", "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
coins = 0
for t in range(a.steps):
    frame = Image.fromarray(np.ascontiguousarray(env.render()))
    d = ImageDraw.Draw(frame)
    d.rectangle([0, 0, 800, 30], fill=(30, 30, 30))
    d.text((8, 4), f"{a.label}    coins: {coins}", font=font, fill=(255, 255, 255))
    if a.show_memory:
        # what the network sees, newest weight brightest, drawn in the car's own frame
        values = mem.get()[0][:obs_dim]
        top = values.max() if values.max() > 1 else 1.0
        d.rectangle([648, 38, 792, 220], fill=(40, 40, 40))
        d.text((660, 42), "memory", font=font, fill=(255, 255, 255))
        for (px, py), val in zip(points, values):
            x, y = 720 + px, 142 - py * 0.8
            c = int(255 * min(val / 2.0, 1.0))
            d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=(c, c // 4, 40),
                      outline=(200, 200, 200))
    ff.stdin.write(frame.tobytes())
    with torch.no_grad():
        act = actor(torch.from_numpy(mem.get())).numpy()[0]
    obs, r, *_ = env.step(act * MAX_SPEED)
    coins += r
    mem.push(obs[None].astype(np.float32))
ff.stdin.close()
ff.wait()
print(a.out, "coins", coins)
