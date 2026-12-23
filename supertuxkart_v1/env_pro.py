"""The "pro" setup: our heavy kart (Pidgin) against random other karts, never a second Pidgin.

pro_solo : alone, nothing given for free; only what it picks up. Learns to drive that kart fast.
pro_race : 5 karts, items on. Same inputs and outputs, so the solo model carries over.

Action: steer and acceleration in [-1, 1], plus one of 8 button combos (nitro, drift, fire).
"""
import numpy as np
import pystk2

from env import KARTS, REF, RESCUE_PENALTY, TRACK, StateEnv
from karts import ALL_KARTS, kart_inputs
from hits import SWATTER, WEAPONS, WINDOW, HitCredit, HitDetector, SwatDetector

BUTTONS = [(i & 1, i >> 1 & 1, i >> 2 & 1) for i in range(8)]  # (nitro, drift, fire)
EPISODE = 900  # 90 s
PRO_DIM = 159 + 8 + 1 + 8  # race view, last buttons, lap clock, 4 opponents x (gap, closing speed)


class ProEnv(StateEnv):
    def __init__(self, task="pro_race", reward="plain", kart="pidgin", seed=0, ai=False, difficulty=2, free_boost=False, lead_weight=0.5, track=TRACK, place_weight=0.0, karts=KARTS, hit_bonus=0.0,
                 miss_cost=0.0, pickup_bonus=0.0, nitro_bonus=0.0, any_kart=False):
        # any_kart: the network is told which kart it drives (10 extra inputs). kart="random" draws one per race.
        self.any_kart, self.random_kart = any_kart, kart == "random"
        self.hit_bonus = hit_bonus  # reward for each rival our cake or bowling ball blows up
        self.miss_cost = miss_cost  # taken at every cake or bowling shot; a hit pays hit_bonus on top
        self.pickup_bonus = pickup_bonus  # reward for getting an item while holding none
        self.nitro_bonus = nitro_bonus  # reward per unit of nitro collected
        self.place_weight = place_weight  # reward every step for running near the front
        self.lead_weight = lead_weight
        self.free_boost = free_boost  # solo only: time trial, which starts the kart with 20 zippers
        self.sub = 1  # video recording uses 3 small steps per decision step
        self.frames, self.on_frame = 1, None  # movie.py: game steps per decision, and what to do after each
        # difficulty of the other karts: 2 = hard (they ease off when far ahead of us), 3 = best (never ease off)
        import gymnasium
        import pystk2_gymnasium
        from pystk2_gymnasium import pystk_process
        from pystk2_gymnasium.envs import AgentSpec
        self.race = task == "pro_race"
        self.solo, self.items, self.reward, self.kart, self.ai = False, True, reward, kart, ai
        self.length_steps = EPISODE
        pystk_process._pro_env = self  # one live environment per process
        if not getattr(pystk_process, "_pro", False):
            plain = pystk_process.DirectSTKInterface.warmup_race

            def warmup(interface, config):
                env_self = pystk_process._pro_env
                # solo stays a normal race with one kart: time trial would hand out free speed boosts (zippers)
                if not env_self.race and env_self.free_boost:
                    config.mode = pystk2.RaceConfig.RaceMode.TIME_TRIAL
                others = [k for k in pystk2.list_karts() if k != env_self.kart]
                rng = np.random.default_rng(config.seed)
                chosen = iter(rng.choice(others, len(config.players), replace=False))
                for player in config.players:
                    pick = str(next(chosen))
                    if player.controller != pystk2.PlayerConfig.Controller.PLAYER_CONTROL and not (
                            env_self.ai and player.kart == env_self.kart):
                        player.kart = pick
                    else:
                        player.kart = env_self.kart
                return plain(interface, config)

            pystk_process.DirectSTKInterface.warmup_race = warmup
            pystk_process._pro = True
        self.env = gymnasium.make(
            "supertuxkart/full-v0", num_kart=karts if self.race else 1, track=track, laps=20,
            use_subprocess=False, disable_env_checker=True, max_episode_steps=EPISODE + 1,
            difficulty=difficulty, agent=AgentSpec(use_ai=ai, kart="pidgin" if kart == "random" else kart))
        self.rng = np.random.default_rng(seed)

    def reset(self, seed=None):
        self.start()
        seed = int(self.rng.integers(2 ** 30)) if seed is None else seed
        if self.random_kart:  # fixed by the race seed, so the same race is the same kart again
            draw = np.random.default_rng(seed + 1)  # a quarter of the races stay Pidgin, the rest any kart
            self.kart = "pidgin" if draw.random() < 0.25 else str(draw.choice(ALL_KARTS))
        o, _ = self.env.reset(seed=seed)
        self.speed, self.combo, self.lap, self.lap_start, self.laps = 0.0, 0, 0, 0, []
        self.lifted, self.drift_steps = False, 0
        self.detector, self.shots, self.hits, self.got_hit, self.hit_credit = HitDetector(), 0, 0, 0, 0.0
        self.credit = HitCredit(self.env.unwrapped.kart_ix, WINDOW * self.sub)
        self.pickups, self.nitro_got, self.holding_since, self.weapon_waits = 0, 0.0, None, []
        self.total_reward, self.shoot_reward, self.pickup_reward = 0.0, 0.0, 0.0
        self.swat_detector, self.swats, self.swatter_uses = SwatDetector(), 0, 0
        return self.observe(o)

    def observe(self, o):
        u = self.env.unwrapped
        last = np.zeros(8, np.float32)
        last[self.combo] = 1
        clock = min((self.t - self.lap_start) * 0.1 / self.sub / 40, 5)
        rivals = np.zeros((4, 2), np.float32)
        me = u.kart_ix
        others = [i for i in range(len(u.progress)) if i != me]
        others.sort(key=lambda i: abs(u.progress[i] - u.progress[me]))  # closest first
        mine = float(np.linalg.norm(u.world.karts[me].velocity))
        for slot, i in enumerate(others[:4]):
            speed = float(np.linalg.norm(u.world.karts[i].velocity))
            rivals[slot] = (u.progress[i] - u.progress[me]) / 50, (speed - mine) / 10
        parts = [self.vector(o), last, np.float32([clock]), np.clip(rivals, -5, 5).ravel()]
        if self.any_kart:
            body = u.world.karts[me]
            parts.append(kart_inputs(self.kart, body.size, body.wheel_base))
        return np.concatenate(parts).astype(np.float32)

    def step(self, action):
        steer, accel = float(np.clip(action[0], -1, 1)), float(np.clip((action[1] + 1) / 2, 0, 1))
        self.combo = int(action[2])
        nitro, drift, fire = BUTTONS[self.combo]
        self.slow = self.slow + 1 if self.speed < 1.5 and self.t > 40 * self.sub else 0
        rescue = int(self.slow >= 30 * self.sub)
        if rescue:
            self.slow = -30 * self.sub
        u = self.env.unwrapped
        kart = u.world.karts[u.kart_ix]
        energy, held, before = kart.energy, kart.powerup.num, np.array(kart.location)
        items_before = [(int(k.powerup.type), k.powerup.num) for k in u.world.karts]
        a = {"acceleration": np.array([accel], np.float32), "steer": np.array([steer], np.float32),
             # braking while firing throws a cake backwards (a fourth action value, 0 or 1)
             "brake": int(len(action) > 3 and action[3]), "drift": drift, "fire": fire, "nitro": nitro, "rescue": rescue}
        for _ in range(self.frames):
            o, _, term, _, info = self.env.step(a)
            if self.on_frame:
                self.on_frame()
        kart = u.world.karts[u.kart_ix]
        self.nitro_steps += int(kart.energy < energy - 1e-3)
        self.fired += int(fire and kart.powerup.num < held)
        self.drift_steps += drift
        self.speed = float(np.linalg.norm(np.ravel(o["velocity"])))
        self.t += 1
        me, length = u.kart_ix, u.track.length
        # no kart moves more than ~4 m a step: bigger jumps are karts being put back
        d = np.clip(np.asarray(u.progress) - np.asarray(u.last_progress), -6, 6)
        r = (d[me] - REF) / 10
        if self.race:
            r += self.lead_weight * (d[me] - np.delete(d, me).mean()) / 10
            r += self.place_weight * (3 - u.world.karts[me].position) / 10
        moved = np.array(kart.location) - before
        flat, up = float(np.hypot(moved[0], moved[2])), float(moved[1])
        if flat < 0.01 and up > 0.1 and not self.lifted:
            self.lifted = True
            self.rescues += 1
            r -= RESCUE_PENALTY
        elif self.lifted and 0.01 < flat < 5 and abs(up) < 0.1:
            self.lifted = False
        blown = self.detector.step({i: (k.location, k.velocity) for i, k in enumerate(u.world.karts)})
        self.got_hit += int(me in blown)
        shooters = []
        for i, (k, (kind, count)) in enumerate(zip(u.world.karts, items_before)):
            # picking up another item also lowers the count, so require the same (or no) item afterwards
            used = k.powerup.num < count and (k.powerup.num == 0 or int(k.powerup.type) == kind)
            if used and kind in WEAPONS and (i != me or fire or self.ai):  # only our seat needs the button
                shooters.append(i)
        self.shots += int(me in shooters)
        swung = items_before[me][0] == SWATTER and kart.powerup.num < items_before[me][1] and (fire or self.ai)
        swats = sum(h == me for h, _ in self.swat_detector.step(
            {i: (k.location, k.velocity, int(k.attachment.type.value)) for i, k in enumerate(u.world.karts)}))
        self.swatter_uses += int(swung)
        self.swats += swats
        used_weapons = int(me in shooters) + int(swung)
        r += self.hit_bonus * swats
        r -= self.miss_cost * used_weapons
        had, has = items_before[me][1], kart.powerup.num
        if has and not had:
            self.pickups += 1
            r += self.pickup_bonus
        if me in shooters and self.holding_since is not None:
            self.weapon_waits.append((self.t - self.holding_since) * 0.1 / self.sub)
        if not has:
            self.holding_since = None
        elif not had or me in shooters:
            self.holding_since = self.t
        gained = max(float(kart.energy - energy), 0.0)
        self.nitro_got += gained
        r += self.nitro_bonus * gained
        share = self.credit.step(self.t, shooters, blown)
        self.hits += int(share > 0)
        self.hit_credit += share
        r += self.hit_bonus * share
        total = u.progress[me]
        if total >= (self.lap + 1) * length:
            took = (self.t - self.lap_start) * 0.1 / self.sub
            self.lap, self.lap_start = self.lap + 1, self.t
            self.laps.append(took)
            if self.reward == "lap":
                r += float(min(10 * np.exp((length / REF * 0.1 - took) / 5), 50))
        if self.reward == "squared":
            x = d[me]
            r += float((x / REF * abs(x / REF) - 1) * REF / 10 - (x - REF) / 10)
        done = self.t >= self.length_steps or term
        # logged apart so that driving and shooting can be plotted on their own, or added up
        self.total_reward += float(r)
        self.shoot_reward += self.hit_bonus * (share + swats) - self.miss_cost * used_weapons
        self.pickup_reward += self.pickup_bonus * bool(has and not had) + self.nitro_bonus * gained
        out = {"distance": float(total), "laps": len(self.laps),
               "best_lap": min(self.laps, default=self.length_steps * 0.1),
               "nitro_steps": self.nitro_steps, "drift_steps": self.drift_steps, "rescues": self.rescues,
               "fired": self.fired, "shots": self.shots, "hits": self.hits, "hit_credit": self.hit_credit, "got_hit": self.got_hit,
               "swats": self.swats, "swatter_uses": self.swatter_uses,
               "pickups": self.pickups, "nitro_got": self.nitro_got,
               "weapon_wait": float(np.mean(self.weapon_waits)) if self.weapon_waits else 0.0,
               "drive_reward": self.total_reward - self.shoot_reward - self.pickup_reward,
               "shoot_reward": self.shoot_reward, "pickup_reward": self.pickup_reward}
        if self.race:
            out.update(position=int(info["position"]),
                       lead=float(total - np.delete(np.asarray(u.progress), me).mean()))
        return self.observe(o), float(r), bool(term), done, out


class FireEnv(ProEnv):
    """A trained driver does steering, throttle, nitro and drift, and is never changed.
    The learner decides one thing: use the held item now (action[2] = 1) or keep it (0).
    The game only reacts to a fresh press, so the button is released for a step in between.
    action[2] = None leaves the item button to the driver."""

    def __init__(self, driver, drive_weight=1.0, skip_empty=False, pace=None, **kw):
        self.pace_range = pace  # (low, high): throttle scale drawn per race, so that rivals stay close
        self.skip_empty = skip_empty  # ask the learner only while an item is held
        self.drive_weight = drive_weight  # how much of the driving reward counts; hit rewards always count fully
        super().__init__(task="pro_race", reward="squared", **kw)
        import torch

        from train import Policy
        data = torch.load(driver, weights_only=False, map_location="cpu")
        self.torch, self.pilot = torch, Policy(data["cfg"])
        self.pilot.load_state_dict(data["policy"])

    def reset(self, seed=None):
        seed = int(self.rng.integers(2 ** 30)) if seed is None else seed
        self.pace = float(np.random.default_rng(seed).uniform(*self.pace_range)) if self.pace_range else 1.0
        self.x, self.pressed = super().reset(seed), False
        if self.skip_empty:
            self.drive_until_item(0.0)
        return self.x

    def holding(self):
        u = self.env.unwrapped
        return u.world.karts[u.kart_ix].powerup.num > 0

    def drive_until_item(self, reward):
        """The driver goes on alone until we hold an item. Rewards on the way (a hit landing after our
        last shot, for example) are added to the decision that came before."""
        term, done, info = False, False, None
        while not done and not self.holding() and self.t < self.length_steps - 1:
            self.pressed = False
            self.x, r, term, done, info = self.drive(0)
            reward += r
        return reward, term, done, info

    def step(self, action):
        self.x, r, term, done, info = self.drive(action[2])
        if self.skip_empty and not done:
            r, later_term, done, later_info = self.drive_until_item(r)
            if later_info is not None:
                term, info = later_term, later_info
            if not done and self.t >= self.length_steps - 1:  # time ran out while empty-handed
                self.x, last, term, done, info = self.drive(0)
                r += last
        return self.x, r, term, done, info

    def drive(self, use):
        with self.torch.no_grad():
            cont, _, p, _ = self.pilot(self.torch.from_numpy(self.x)[None], deterministic=True)
        combo = int(p[0].argmax())
        if use is not None:
            self.pressed = bool(use) and not self.pressed
            combo = combo % 4 + 4 * self.pressed  # nitro and drift as the driver wants them
        credit = self.hit_credit + self.swats
        self.x, r, term, done, info = super().step([float(cont[0, 0]), (float(cont[0, 1]) + 1) * self.pace - 1, combo])
        hit_reward = self.hit_bonus * (self.hit_credit + self.swats - credit)
        r = self.drive_weight * (r - hit_reward) + hit_reward
        return self.x, r, term, done, info


class ShooterEnv(ProEnv):
    """The other way round from FireEnv: the learner drives (steering, throttle, nitro, drift) and a
    trained, fixed shooter decides when to use the held item. The learner's fire bit is ignored.
    sample: draw the shooter's decision from its probabilities instead of taking the likelier one."""

    def __init__(self, shooter, sample=False, **kw):
        super().__init__(task="pro_race", **kw)
        import torch

        from train import Policy
        data = torch.load(shooter, weights_only=False, map_location="cpu")
        self.torch, self.shooter, self.sample = torch, Policy(data["cfg"]), sample
        self.shooter.load_state_dict(data["policy"])
        self.dice = torch.Generator()

    def reset(self, seed=None):
        seed = int(self.rng.integers(2 ** 30)) if seed is None else seed
        self.dice.manual_seed(seed)
        self.x, self.pressed = super().reset(seed), False
        return self.x

    def step(self, action):
        with self.torch.no_grad():
            p = self.shooter(self.torch.from_numpy(self.x)[None], deterministic=True)[2][0]
        use = int(self.torch.multinomial(p, 1, generator=self.dice)) if self.sample else int(p.argmax())
        self.pressed = bool(use) and not self.pressed  # the game only reacts to a fresh press
        self.x, r, term, done, info = super().step([action[0], action[1], int(action[2]) % 4 + 4 * self.pressed])
        return self.x, r, term, done, info
