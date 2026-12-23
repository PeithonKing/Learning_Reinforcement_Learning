"""Aiming as prediction: will a cake or bowling ball fired now hit somebody?

features()  the situation seen from one kart (works for any kart, so the game AI's shots teach too)
HitModel    small network: features -> chance of a hit within HitCredit's window
            One more input says whose shot it is: the game AI can also throw backwards, we cannot.
            (A second one recorded holding the brake while firing; it turned out to change nothing.)
"""
import numpy as np
import torch
import torch.nn as nn

from hits import BOWLING, CAKE, SWATTER

AHEAD = (-10, 5, 10, 20, 35, 50, 75)  # metres along the track where the centre line is looked at
SLOTS = 4  # other karts, nearest first
FEATURES = 5 + 3 * len(AHEAD) + SLOTS * 12


class TrackLine:
    def __init__(self, track):
        nodes = np.asarray(track.path_nodes, float)  # segments, (start, end), xyz
        along = np.asarray(track.path_distance, float)
        order = np.argsort(along[:, 0])
        self.along, self.points, self.length = along[order, 0], nodes[order, 0], float(track.length)

    def at(self, distance):
        distance %= self.length
        return np.array([np.interp(distance, self.along, self.points[:, axis]) for axis in range(3)])


def features(karts, line, me):
    own = karts[me]
    here = np.array(own.location, float)
    forward = np.array(own.front, float) - here
    forward /= np.linalg.norm(forward) + 1e-9
    right = np.cross((0.0, 1.0, 0.0), forward)
    right /= np.linalg.norm(right) + 1e-9
    axes = np.stack([right, np.cross(forward, right), forward])
    velocity = np.array(own.velocity, float)
    kind, count = int(own.powerup.type), own.powerup.num
    out = [np.linalg.norm(velocity) / 20, float(kind == CAKE), float(kind == BOWLING), float(kind == SWATTER), count / 3]
    for metres in AHEAD:
        out.extend(axes @ (line.at(own.distance_down_track + metres) - here) / 20)
    others = [(float(np.linalg.norm(np.array(k.location, float) - here)), i) for i, k in enumerate(karts) if i != me]
    others.sort()
    for slot in range(SLOTS):
        if slot >= len(others):
            out.extend([0.0] * 12)
            continue
        distance, i = others[slot]
        other = karts[i]
        out.extend(axes @ (np.array(other.location, float) - here) / 20)
        out.extend(axes @ (np.array(other.velocity, float) - velocity) / 20)
        out.extend([(other.overall_distance - own.overall_distance) / 50, distance / 20,
                    float(other.shield_time > 0), float(other.jumping), float(int(other.attachment.type.value)) / 5, 1.0])
    return np.clip(np.nan_to_num(np.asarray(out, np.float32)), -5, 5)


def target_geometry(x):
    """What matters for a throw, worked out from each other kart's position and velocity: its angle
    off our nose, whether it is ahead, how fast the gap closes, and where it will be when a throw
    arrives (about distance / 25 m/s later). x: (batch, inputs) -> (batch, SLOTS * 6)."""
    first = 5 + 3 * len(AHEAD)
    slots = x[:, first:first + SLOTS * 12].reshape(len(x), SLOTS, 12)
    side, front = slots[..., 0], slots[..., 2]
    side_speed, front_speed = slots[..., 3], slots[..., 5]
    distance = torch.sqrt(side ** 2 + front ** 2) + 0.05
    arrival = distance * 20 / 25
    out = torch.stack([torch.atan2(side, front.abs() + 1e-6), (front > 0).float(),
                       (side * side_speed + front * front_speed) / distance,
                       side + side_speed * arrival, front + front_speed * arrival, 1 / (1 + 4 * distance)], -1)
    return (out * slots[..., 11:12]).flatten(1).clamp(-5, 5)


class HitModel(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FEATURES + 2 + SLOTS * 6, hidden), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(torch.cat([x, target_geometry(x)], 1))[:, 0]

    @torch.no_grad()
    def chance(self, x):
        ours = np.append(x, np.float32([0, 0]))  # last inputs: not a game AI shot, (unused) brake
        return float(torch.sigmoid(self(torch.from_numpy(ours)[None]))[0])


def load_models(path):
    """A file holding several HitModels (an ensemble); their chances are averaged."""
    saved = torch.load(path, weights_only=False, map_location="cpu")
    models = []
    for state in saved["models"]:
        model = HitModel(saved["hidden"])
        model.load_state_dict(state)
        models.append(model.eval())
    return lambda x: sum(m.chance(x) for m in models) / len(models)
