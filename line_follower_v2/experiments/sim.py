"""Batched NumPy copy of line_follower_v0/v1 physics, sensors and coin reward.

Same numbers as the original gym env (see verify.py), but steps many cars at once.
"""
import os
import sys
from pathlib import Path

import numpy as np
from matplotlib import image

# the repo root: LRL_REPO if set, else the nearest parent folder that holds gym_envs/
REPO = Path(os.environ.get("LRL_REPO") or next((q for q in Path(__file__).resolve().parents if (q / "gym_envs").is_dir()), Path.home() / "Learning_Reinforcement_Learning"))
sys.path.insert(0, str(REPO / "gym_envs"))
TRACKS = REPO / "gym_envs/line_follower_v0/tracks"

H, W = 500, 800
DT = 0.05
MAX_SPEED = 3.0

# LF1 actions as (left, right) in units of MAX_SPEED
ACTIONS = {
    "lf1": [(0, 1), (1, 1), (1, 0)],
    # adds spin-in-place turns
    "pivot": [(-1, 1), (0, 1), (1, 1), (1, 0), (1, -1)],
    # adds gentle turns
    "fine": [(0, 1), (0.5, 1), (1, 1), (1, 0.5), (1, 0)],
    # LF1 turns plus half speed
    "slow": [(0, 1), (1, 1), (1, 0), (0, .5), (.5, .5), (.5, 0)],
}


def sensor_layout(rows=4, cols=3, x_spacing=40, y_spacing=20):
    """Sensor positions in car frame, taken from the original Car class."""
    from line_follower_v0.envs.car import Car
    car = Car(sensor_grid=(rows, cols), x_spacing=x_spacing, y_spacing=y_spacing)
    return car.sensor_points.astype(np.float64)


class Sim:
    def __init__(self, n, track="square_orig", sensors=(4, 3, 40, 20), wheelbase=None,
                 hitbox=40, max_steps=200, seed=0, accel=0.0):
        img = image.imread(TRACKS / f"{track}.png")
        self.img = (1 - np.dot(img[..., :4], [0.25] * 4)).astype(bool)
        wp = np.load(TRACKS / f"{track}_waypoints.npy")[::10]
        self.wp = np.stack([wp, wp[::-1]])  # [direction, i, xy]
        self.m = len(wp)
        self.points = sensor_layout(*sensors)
        self.obs_dim = len(self.points)
        self.n = n
        # original Car: distance between wheels = car width = sensors across * y spacing
        self.wheelbase = wheelbase or sensors[0] * sensors[3]
        self.hitbox, self.max_steps = hitbox, max_steps
        self.rng = np.random.default_rng(seed)
        self.pos = np.zeros((n, 2))
        self.ang = np.zeros(n)
        self.dir = np.zeros(n, int)
        self.inv = np.zeros(n, bool)
        self.ptr = np.zeros(n, int)
        self.t = np.zeros(n, int)
        # inertia: with accel > 0 the action is an acceleration (wheel-speed units per second, scaled by
        # the action in -1..1); self.wheel is the actual speed. Without it, self.wheel = the action.
        self.accel = accel
        self.wheel = np.zeros((n, 2))

    def reset(self, mask=None, start=None, direction=None, invert=None):
        idx = np.arange(self.n) if mask is None else np.flatnonzero(mask)
        k = len(idx)
        if start is None:
            start = self.rng.integers(0, self.m - 1, k)
        if direction is None:
            direction = self.rng.integers(0, 2, k)
        if invert is None:
            invert = self.rng.integers(0, 2, k).astype(bool)
        this = self.wp[direction, start]
        vec = self.wp[direction, (start + 1) % self.m] - this
        self.ang[idx] = np.arctan2(-vec[:, 1], vec[:, 0])
        self.pos[idx] = np.stack([this[:, 0], H - this[:, 1]], 1)
        self.dir[idx], self.inv[idx] = direction, invert
        self.ptr[idx] = (start + 2) % self.m
        self.t[idx] = 0
        self.wheel[idx] = 0

    def sensor_xy(self):
        """Sensor positions in image coordinates, shape (n, sensors, 2)."""
        th = self.ang - np.pi / 2
        c, s = np.cos(th)[:, None], np.sin(th)[:, None]
        px, py = self.points[:, 0], self.points[:, 1]
        x = c * px - s * py + self.pos[:, :1]
        y = s * px + c * py + self.pos[:, 1:]
        return np.stack([x, H - y], 2)

    def obs(self):
        xy = np.trunc(self.sensor_xy()).astype(int)
        x, y = xy[..., 0], xy[..., 1]
        h, w = self.img.shape  # any track size; 800 x 500 for the original tracks
        inside = (x >= -w) & (x < w) & (y >= -h) & (y < h)  # negative wraps, like original
        val = self.img[np.where(inside, y, 0), np.where(inside, x, 0)]
        val = val ^ self.inv[:, None]
        return (val & inside).astype(np.float32)

    def step(self, speeds):
        """speeds: (n, 2) left/right wheel speeds in original units [-3, 3]
        (with inertia: acceleration commands in the same units, x accel / MAX_SPEED per second)."""
        if self.accel:
            self.wheel = np.clip(self.wheel + speeds / MAX_SPEED * self.accel * DT, -MAX_SPEED, MAX_SPEED)
            speeds = self.wheel
        else:
            self.wheel = np.asarray(speeds, float).copy()
        left, right = speeds[:, 0] * 100.0, speeds[:, 1] * 100.0
        d_ang = (right - left) / self.wheelbase * DT
        move = self.ang + d_ang / 2
        dist = (right + left) * DT / 2
        self.pos[:, 0] += dist * np.cos(move)
        self.pos[:, 1] += dist * np.sin(move)
        self.ang += d_ang
        obs = self.obs()
        reward = np.zeros(self.n)
        here = np.stack([self.pos[:, 0], H - self.pos[:, 1]], 1)
        live = np.arange(self.n)
        for _ in range(self.m):
            coin = self.wp[self.dir[live], self.ptr[live]]
            live = live[np.linalg.norm(here[live] - coin, axis=1) < self.hitbox]
            if not len(live):
                break
            reward[live] += 1
            self.ptr[live] = (self.ptr[live] + 1) % self.m
        self.t += 1
        return obs, reward, self.t > self.max_steps
