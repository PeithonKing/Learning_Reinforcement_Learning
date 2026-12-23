"""ProEnv in which a hit model decides when the held item is used; whoever calls step() only drives."""
import numpy as np

from aim import TrackLine, features, load_models
from env_pro import ProEnv
from hits import BOWLING, SWATTER, WEAPONS

ZIPPER = 4

AIMED = (*WEAPONS, SWATTER)


class AimEnv(ProEnv):
    """Cake, bowling ball and swatter are used when the model gives at least `threshold` chance of a hit.
    After `patience` seconds of holding one, `late_threshold` is enough (a full slot blocks new items).
    The swatter has its own thresholds (its score is expected swats / 3). The zipper is a speed
    boost, so like nitro it is the driver's decision. Every other item is used at once.

    pace: throttle scale. hold_pace: throttle scale while an aimed item is held and we lead its
    nearest rival by more than `chase_lead` metres (wait for the others, then shoot)."""

    def __init__(self, model, threshold=0.4, late_threshold=0.2, patience=20.0, pace=1.0, hold_pace=None,
                 chase_lead=15.0, swat_threshold=0.2, late_swat_threshold=0.08,
                 bowl_threshold=None, late_bowl_threshold=None, wait_speed=0.0, **kw):
        super().__init__(task="pro_race", **kw)
        self.chance = load_models(model) if isinstance(model, str) else model
        self.threshold, self.late_threshold, self.patience = threshold, late_threshold, patience
        self.pace, self.hold_pace, self.chase_lead = pace, pace if hold_pace is None else hold_pace, chase_lead
        self.swat_threshold, self.late_swat_threshold = swat_threshold, late_swat_threshold
        self.wait_speed = wait_speed  # if > 0: no faster than this while every rival is chase_lead behind
        # threshold / late_threshold are the cake's; the bowling ball uses them too unless given its own
        self.bowl_threshold = threshold if bowl_threshold is None else bowl_threshold
        self.late_bowl_threshold = late_threshold if late_bowl_threshold is None else late_bowl_threshold

    def reset(self, seed=None):
        x = super().reset(seed)
        self.pressed, self.aim_since, self.line = False, None, TrackLine(self.env.unwrapped.track)
        self.shot_log = []  # [item, score when used, hits] of every use of an aimed item
        return x

    def step(self, action):
        u = self.env.unwrapped
        me, karts = u.kart_ix, u.world.karts
        kind, count = int(karts[me].powerup.type), karts[me].powerup.num
        pace, want = self.pace, bool(count)
        waiting = self.wait_speed > 0 and self.speed > self.wait_speed and min(
            u.progress[me] - p for i, p in enumerate(u.progress) if i != me) > self.chase_lead
        if kind == ZIPPER:
            want = bool(count) and int(action[2]) >= 4  # the driver's fire button
        if count and kind in AIMED:
            self.aim_since = self.t if self.aim_since is None else self.aim_since
            late = (self.t - self.aim_since) * 0.1 >= self.patience
            if kind == SWATTER:
                needed = self.late_swat_threshold if late else self.swat_threshold
            elif kind == BOWLING:
                needed = self.late_bowl_threshold if late else self.bowl_threshold
            else:
                needed = self.late_threshold if late else self.threshold
            seen = features(karts, self.line, me)
            score = self.chance(seen)
            want = score >= needed
            gaps = [u.progress[me] - p for i, p in enumerate(u.progress) if i != me]
            if min(gaps) > self.chase_lead:  # every rival is well behind us
                pace = self.hold_pace
        else:
            self.aim_since = None
        self.pressed = bool(want) and not self.pressed  # the game only reacts to a fresh press
        if self.pressed:
            self.aim_since = None
        if self.pressed and kind in AIMED:
            self.shot_log.append([kind, score, 0.0])
        credit, swats = self.hit_credit, self.swats
        throttle, buttons = (float(action[1]) + 1) * pace - 1, int(action[2]) % 4
        if waiting:  # coast, no nitro: let the others catch up
            throttle, buttons = -1.0, buttons & 2
        x, r, term, done, info = super().step([action[0], throttle, buttons + 4 * self.pressed])
        for gained, kinds in ((self.hit_credit - credit, WEAPONS), (self.swats - swats, (SWATTER,))):
            if gained:
                latest = next((shot for shot in reversed(self.shot_log) if shot[0] in kinds), None)
                if latest:
                    latest[2] += gained
        return x, r, term, done, info
