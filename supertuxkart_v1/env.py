"""SuperTuxKart for our SAC: one agent kart against built-in AI karts.

StateEnv  : numbers only (kart's view of track, items, karts, own state).
CameraEnv : the rendered 256x144 picture only. No numbers.

Action: steer and acceleration in [-1, 1], plus one of 4 item combos (nitro, fire).
Reward: metres of track progress / 10. In "items" mode, add half of the progress
gained on the average opponent (so hurting others pays, and so does nitro).
"""
import numpy as np
import pystk2

TRACK = "lighthouse"
KARTS = 5
EPISODE = 600  # steps of 0.1 s = one minute of racing
COMBOS = [(0, 0), (1, 0), (0, 1), (1, 1)]  # (nitro, fire); in "solo": (nitro, drift)
SOLO_EPISODE = 900   # 90 s alone on the track, a bit over two laps
REF = 2.3            # metres per step (23 m/s), the pace rewards are compared with
RESCUE_PENALTY = 10  # solo: taken off the reward every time the kart has to be put back
SOLO_EXTRA = 5       # extra numbers for solo: last button choice (4), time in this lap (1)
H, W = 144, 256


def solo_reward(d, kind, lap_time=None, ref_lap=None):
    """d = metres gained this step. Every kind pays more for going faster.

    plain   : metres beyond the reference pace
    squared : speed squared, so a little extra speed is worth more
    lap     : plain, plus a bonus at each finished lap that grows exponentially as it gets quicker
    """
    d = float(np.clip(d, -6, 6))  # a kart moves ~4 m per step at most; bigger means it was put back
    if kind == "squared":
        r = (d / REF * abs(d / REF) - 1) * REF / 10
    else:
        r = (d - REF) / 10
    if kind == "lap" and lap_time is not None:
        r += min(10 * np.exp((ref_lap - lap_time) / 5), 50)
    return float(r)


def reward_from(progress, last, me, items):
    d = np.asarray(progress) - np.asarray(last)
    r = d[me] / 10
    if items:
        r += 0.5 * (d[me] - np.delete(d, me).mean()) / 10
    return float(r)


class Common:
    """Episode bookkeeping and the automatic rescue of a stuck kart."""

    def start(self):
        self.t = self.slow = self.nitro_steps = self.fired = self.rescues = 0

    def buttons(self, action, speed):
        steer, accel, combo = float(action[0]), float(action[1]), int(action[2])
        nitro, fire = COMBOS[combo]
        self.slow = self.slow + 1 if speed < 1.5 and self.t > 40 else 0
        rescue = int(self.slow >= 30)
        if rescue:
            self.slow = -30  # give the rescue time to happen
            self.rescues += 1
        return float(np.clip(steer, -1, 1)), float(np.clip((accel + 1) / 2, 0, 1)), nitro, fire, rescue

    def info(self, progress, me, position):
        return {"distance": float(progress[me]), "position": int(position),
                "lead": float(progress[me] - np.delete(np.asarray(progress), me).mean()),
                "nitro_steps": self.nitro_steps, "fired": self.fired, "rescues": self.rescues}


class StateEnv(Common):
    def __init__(self, items=False, seed=0, ai=False, task="race", reward="plain"):
        import gymnasium
        import pystk2_gymnasium
        from pystk2_gymnasium import pystk_process
        from pystk2_gymnasium.envs import AgentSpec
        self.items, self.ai, self.solo, self.reward = items, ai, task == "solo", reward
        self.length_steps = SOLO_EPISODE if self.solo else EPISODE
        if self.solo and not getattr(pystk_process, "_time_trial", False):
            plain = pystk_process.DirectSTKInterface.warmup_race

            def time_trial(interface, config):
                config.mode = pystk2.RaceConfig.RaceMode.TIME_TRIAL  # only nitro cans on track
                return plain(interface, config)

            pystk_process.DirectSTKInterface.warmup_race = time_trial
            pystk_process._time_trial = True
        self.env = gymnasium.make(
            "supertuxkart/full-v0", num_kart=1 if self.solo else KARTS, track=TRACK, laps=20,
            use_subprocess=False, disable_env_checker=True, max_episode_steps=self.length_steps + 1,
            agent=AgentSpec(use_ai=ai))
        self.rng = np.random.default_rng(seed)

    def reset(self, seed=None):
        self.start()
        seed = int(self.rng.integers(2 ** 30)) if seed is None else seed
        o, _ = self.env.reset(seed=seed)
        self.speed = 0.0
        self.combo, self.lap, self.lap_start, self.laps = 0, 0, 0, []
        self.lifted = False
        return self.observe(o)

    def observe(self, o):
        v = self.vector(o)
        if not self.solo:
            return v
        last = np.zeros(4, np.float32)
        last[self.combo] = 1
        clock = min((self.t - self.lap_start) * 0.1 / 40, 5)
        return np.concatenate([v, last, np.float32([clock])])

    def solo_step(self, action):
        steer, accel = float(np.clip(action[0], -1, 1)), float(np.clip((action[1] + 1) / 2, 0, 1))
        self.combo = int(action[2])
        nitro, drift = COMBOS[self.combo]
        self.slow = self.slow + 1 if self.speed < 1.5 and self.t > 40 else 0
        rescue = int(self.slow >= 30)
        if rescue:
            self.slow = -30
        u = self.env.unwrapped
        energy = u.world.karts[u.kart_ix].energy
        before = np.array(u.world.karts[u.kart_ix].location)
        a = {"acceleration": np.array([accel], np.float32), "steer": np.array([steer], np.float32),
             "brake": 0, "drift": drift, "fire": 0, "nitro": nitro, "rescue": rescue}
        o, _, term, _, _ = self.env.step(a)
        self.nitro_steps += int(u.world.karts[u.kart_ix].energy < energy - 1e-3)
        self.drift_steps = getattr(self, "drift_steps", 0) * (self.t > 0) + drift
        self.speed = float(np.linalg.norm(np.ravel(o["velocity"])))
        self.t += 1
        length, total = u.track.length, u.progress[u.kart_ix]
        lap_time = None
        if total >= (self.lap + 1) * length:
            lap_time = (self.t - self.lap_start) * 0.1
            self.lap, self.lap_start = self.lap + 1, self.t
            self.laps.append(lap_time)
        d = total - u.last_progress[u.kart_ix]
        r = solo_reward(d, self.reward, lap_time, length / REF * 0.1)
        # Rescue (ours or the game's own): the kart is lifted straight up and later set down
        moved = np.array(u.world.karts[u.kart_ix].location) - before
        flat, up = float(np.hypot(moved[0], moved[2])), float(moved[1])
        if flat < 0.01 and up > 0.1 and not self.lifted:
            self.lifted = True
            self.rescues += 1
            r -= RESCUE_PENALTY
        elif self.lifted and 0.01 < flat < 5 and abs(up) < 0.1:
            self.lifted = False  # driving again
        done = self.t >= self.length_steps or term
        info = {"distance": float(total), "laps": len(self.laps),
                "best_lap": min(self.laps, default=self.length_steps * 0.1),
                "nitro_steps": self.nitro_steps, "drift_steps": self.drift_steps, "rescues": self.rescues}
        return self.observe(o), r, bool(term), done, info

    def vector(self, o):
        """Fixed-length, roughly unit-sized description of what the kart sees."""
        u = self.env.unwrapped
        length = u.track.length

        def pad(seq, n, dim, scale):
            out = np.zeros((n, dim), np.float32)
            for i, v in enumerate(list(seq)[:n]):
                out[i] = np.ravel(v) / scale
            return out.ravel()

        def onehot(i, n):
            v = np.zeros(n, np.float32)
            v[min(max(int(i), 0), n - 1)] = 1
            return v

        here = float(np.ravel(o["distance_down_track"])[0])
        rel = [((np.ravel(p) - here + length / 2) % length) - length / 2 for p in list(o["paths_distance"])[:5]]
        items_type = list(o["items_type"])[:5]
        parts = [
            pad(rel, 5, 2, 20), pad(o["paths_width"], 5, 1, 10), pad(o["paths_start"], 5, 3, 20),
            pad(o["paths_end"], 5, 3, 20), pad(o["items_position"], 5, 3, 20), pad(o["karts_position"], 5, 3, 20),
            np.ravel(o["center_path"]) / 5, np.ravel(o["center_path_distance"]) / 5,
            np.ravel(o["velocity"]) / 20, np.ravel(o["front"]), np.ravel(o["energy"]) / 5,
            np.ravel(o["attachment_time_left"]) / 5, np.ravel(o["max_steer_angle"]),
            np.ravel(o["shield_time"]) / 5, np.ravel(o["skeed_factor"]),
            [np.sin(2 * np.pi * here / length), np.cos(2 * np.pi * here / length)],  # where on the lap
        ]
        for i in range(5):  # empty slot = all zeros
            parts.append(onehot(items_type[i], 7) if i < len(items_type) else np.zeros(7))
        parts += [onehot(o["attachment"], 10), onehot(o["powerup_type"], 11),
                  onehot(o["powerup_count"], 6), onehot(o["phase"], 4), [float(o["jumping"])]]
        v = np.concatenate([np.ravel(p) for p in parts]).astype(np.float32)
        return np.clip(np.nan_to_num(v), -5, 5)

    def step(self, action):
        if self.solo:
            return self.solo_step(action)
        steer, accel, nitro, fire, rescue = self.buttons(action, self.speed)
        a = {"acceleration": np.array([accel], np.float32), "steer": np.array([steer], np.float32),
             "brake": 0, "drift": 0, "fire": fire, "nitro": nitro, "rescue": rescue}
        u = self.env.unwrapped
        kart = u.world.karts[u.kart_ix]
        energy, held = kart.energy, kart.powerup.num
        o, _, term, _, info = self.env.step(a)
        kart = u.world.karts[u.kart_ix]
        self.nitro_steps += int(kart.energy < energy - 1e-3)
        self.fired += int(fire and kart.powerup.num < held)
        self.speed = float(np.linalg.norm(np.ravel(o["velocity"])))
        self.t += 1
        r = reward_from(u.progress, u.last_progress, u.kart_ix, self.items)
        done = self.t >= EPISODE or term
        return self.vector(o), r, bool(term), done, self.info(u.progress, u.kart_ix, info["position"])


class CameraEnv(Common):
    """Raw pystk2 race that returns only the picture seen behind our kart."""

    started = False

    def __init__(self, items=False, seed=0):
        self.items = items
        if not CameraEnv.started:
            g = pystk2.GraphicsConfig.ld()
            g.screen_width, g.screen_height = W, H
            pystk2.init(g)
            CameraEnv.started = True
        self.rng = np.random.default_rng(seed)
        self.race = None

    def reset(self, seed=None):
        self.start()
        if self.race is not None:
            self.race.stop()
            del self.race
        seed = int(self.rng.integers(2 ** 30)) if seed is None else seed
        rng = np.random.default_rng(seed)
        cfg = pystk2.RaceConfig(num_kart=KARTS, track=TRACK, laps=20, difficulty=2,
                                seed=int(rng.integers(2 ** 16)))
        self.me = int(rng.integers(KARTS))
        for i in range(KARTS):
            if i > 0:
                cfg.players.append(pystk2.PlayerConfig())
            cfg.players[i].controller = (pystk2.PlayerConfig.Controller.PLAYER_CONTROL if i == self.me
                                         else pystk2.PlayerConfig.Controller.AI_CONTROL)
            cfg.players[i].camera_mode = (pystk2.PlayerConfig.CameraMode.ON if i == self.me
                                          else pystk2.PlayerConfig.CameraMode.OFF)
        # never set cfg.num_cameras: the picture then follows a leading AI kart
        self.race = pystk2.Race(cfg)
        self.race.start()
        self.world = pystk2.WorldState()
        self.length = None
        track = pystk2.Track()
        track.update()
        self.length = track.length
        self.race.step(pystk2.Action())
        self.world.update()
        self.progress = np.zeros(KARTS)
        self.down = np.array([k.distance_down_track for k in self.world.karts])
        return self.image()

    def image(self):
        img = np.asarray(self.race.render_data[0].image, np.uint8)
        assert img.shape == (H, W, 3), img.shape
        return img.transpose(2, 0, 1).copy()

    def step(self, action):
        me = self.world.karts[self.me]
        steer, accel, nitro, fire, rescue = self.buttons(action, float(np.linalg.norm(me.velocity)))
        energy, held = me.energy, me.powerup.num
        a = pystk2.Action(steer=steer, acceleration=accel, nitro=bool(nitro), fire=bool(fire),
                          rescue=bool(rescue))
        self.race.step([a])
        self.world.update()
        me = self.world.karts[self.me]
        self.nitro_steps += int(me.energy < energy - 1e-3)
        self.fired += int(fire and me.powerup.num < held)
        down = np.array([k.distance_down_track for k in self.world.karts])
        d = (down - self.down + self.length / 2) % self.length - self.length / 2
        self.down, last = down, self.progress.copy()
        self.progress = self.progress + d
        self.t += 1
        r = reward_from(self.progress, last, self.me, self.items)
        term = bool(me.has_finished_race)
        return (self.image(), r, term, self.t >= EPISODE or term,
                self.info(self.progress, self.me, me.position))
