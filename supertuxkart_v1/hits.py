"""Detect a kart being blown up by a cake or bowling ball.

The game reports no hit event. But while a kart is in the explosion animation it is moved straight
up and down (about 2.5 m, 1.5 s) while its speed reading stays at the old high value. Normal driving
moves 0.1 x speed per step, so "not moving sideways although fast" marks it.
Measured on 100 two-kart AI races: 91 such episodes; 74 began 0.1-4.5 s after a cake or bowling shot.
Not detected: swatter, plunger, bubblegum, parachute, anvil."""
import numpy as np

CAKE, BOWLING, SWATTER = 2, 3, 7  # item (powerup) numbers
WEAPONS = (CAKE, BOWLING)
SWATTING = 3  # attachment number of a kart that is swinging the swatter
SWAT_REACH = 4.5  # metres
WINDOW = 15  # steps of 0.1 s in which a hit may be credited to a shot (90% of hits come within 1.1 s)
WARMUP = 40  # the start of the race moves karts around


class HitDetector:
    def __init__(self):
        self.last, self.run, self.t = {}, {}, 0

    def step(self, karts):
        """karts: {index: (location, velocity)} after this step. Returns the indices just blown up."""
        self.t += 1
        out = []
        for i, (loc, vel) in karts.items():
            loc = np.array(loc, float)
            if i in self.last:
                moved = np.hypot(loc[0] - self.last[i][0], loc[2] - self.last[i][2])
                frozen = moved < 0.15 and np.hypot(vel[0], vel[2]) > 3 and self.t > WARMUP
                if frozen:
                    self.run[i] = self.run.get(i, 0) + 1 if self.run.get(i, 0) >= 0 else -1
                    if self.run[i] == 2:
                        out.append(i)
                        self.run[i] = -1  # counted: wait until it moves again
                elif moved >= 0.15:
                    self.run[i] = 0
            self.last[i] = loc
        return out


class SwatDetector:
    """A swatted kart loses about a third of its speed within one step, next to a kart holding the
    swatter. Unlike a cake, the swatter tells whose hit it was."""

    def __init__(self):
        self.speed, self.holding, self.quiet_until, self.t = {}, set(), {}, 0

    def step(self, karts):
        """karts: {index: (location, velocity, attachment number)}. Returns [(swatter holder, victim)]."""
        self.t += 1
        holding = {i for i, (_, _, attached) in karts.items() if attached == SWATTING}
        out = []
        for i, (loc, vel, _) in karts.items():
            speed = float(np.linalg.norm(vel))
            before = self.speed.get(i, 0.0)
            self.speed[i] = speed
            if self.t <= WARMUP or before < 8 or speed > 0.75 * before or self.t < self.quiet_until.get(i, 0):
                continue
            near = [(float(np.linalg.norm(np.subtract(karts[h][0], loc))), h) for h in (holding | self.holding) if h != i]
            if near and min(near)[0] < SWAT_REACH:
                out.append((min(near)[1], i))
                self.quiet_until[i] = self.t + 30
        self.holding = holding
        return out


class HitCredit:
    """Shares the credit for a blown-up rival among everyone who fired a weapon shortly before.

    If only we fired within the window we get 1, if one other kart fired too we get 1/2, with two
    others 1/3, and so on. Each of our shots is rewarded at most once.
    """

    def __init__(self, own_kart, window_steps):
        self.own_kart, self.window_steps = own_kart, window_steps
        self.last_shot_step = {}  # kart index -> step of its latest cake or bowling shot
        self.credited_shot_step = None

    def step(self, step_count, shooters, blown_up):
        """shooters, blown_up: karts that fired / were blown up in this step. Returns our share, 0 to 1."""
        for kart in shooters:
            self.last_shot_step[kart] = step_count
        recent = {kart for kart, shot_step in self.last_shot_step.items() if step_count - shot_step <= self.window_steps}
        own_shot_step = self.last_shot_step.get(self.own_kart)
        if self.own_kart not in recent or own_shot_step == self.credited_shot_step:
            return 0.0
        if all(kart == self.own_kart for kart in blown_up):
            return 0.0
        self.credited_shot_step = own_shot_step
        return 1.0 / len(recent)
