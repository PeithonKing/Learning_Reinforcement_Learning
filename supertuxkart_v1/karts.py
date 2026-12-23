"""Numbers describing a kart, so one network can drive any of them.

SuperTuxKart gives every kart one of three weight classes (kart.xml) with fixed physics per class
(kart_characteristics.xml); bodies differ in size from kart to kart. The values here are relative to
Pidgin and divided by their spread over the karts: Pidgin is all zeros, others are roughly -2 to 2."""
import numpy as np

CLASSES = {
    "light": ("hexley", "kiki", "sara_the_racer", "wilber"),
    "medium": ("adiumy", "emule", "gavroche", "gnu", "konqi", "nolok", "sara_the_wizard", "suzanne", "tux", "xue"),
    "heavy": ("amanda", "beastie", "pidgin", "puffy"),
}
CLASS_OF = {kart: name for name, karts in CLASSES.items() for kart in karts}
ALL_KARTS = tuple(sorted(CLASS_OF))
# mass, engine power, top speed, brake strength, turn radius, nitro push  (each relative to the base kart)
PHYSICS = {"light": (0.6, 0.8, 0.95, 1.0, 0.769, 0.6),
           "medium": (0.75, 0.875, 1.0, 0.8, 0.885, 0.75),
           "heavy": (1.0, 1.0, 1.05, 0.6, 1.0, 1.0)}
PHYSICS_SPREAD = np.float32([0.16, 0.08, 0.04, 0.16, 0.09, 0.16])
PIDGIN_BODY = np.float32([0.78, 0.63, 1.24, 0.87])  # width, height, length, wheel base
BODY_SPREAD = np.float32([0.1, 0.12, 0.2, 0.15])
KART_DIM = len(PHYSICS_SPREAD) + len(BODY_SPREAD)


def kart_inputs(name, size, wheel_base):
    physics = (np.float32(PHYSICS[CLASS_OF[name]]) - np.float32(PHYSICS["heavy"])) / PHYSICS_SPREAD
    body = (np.float32([*size, wheel_base]) - PIDGIN_BODY) / BODY_SPREAD
    if name == "pidgin":
        body = body * 0  # exact zeros despite rounding
    return np.clip(np.concatenate([physics, body]), -5, 5).astype(np.float32)
