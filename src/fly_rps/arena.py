"""The three pads (rock, paper, scissors) and where they sit.

Pads are visual only: they have no collisions, so the fly just walks over them. Each pad is a
'mocap' body, which is MuJoCo's way of having an object you can move freely between rounds.
"""
from __future__ import annotations

import math

import numpy as np
from flygym.utils.mjcf import GEOM_TYPES

KINDS = ("rock", "paper", "scissors")
PAD_RADIUS = 3.5          # mm; the fly counts as "on the pad" within this distance
ROW_DISTANCE_RANGE = (12.0, 16.0)   # mm straight ahead of the start point, for the whole row
SPACING = 10.0            # mm between neighbouring pads along the row


def _quat_z(degrees: float) -> tuple:
    a = math.radians(degrees) / 2
    return (math.cos(a), 0.0, 0.0, math.sin(a))


def _geom(body, shape, size, pos, rgba, quat=(1, 0, 0, 0)):
    body.add_geom(
        type=GEOM_TYPES[shape], size=size, pos=pos, quat=quat, rgba=rgba,
        contype=0, conaffinity=0,
    )


HIDDEN_Z = -20.0          # pads parked this far under the floor are invisible
BLANK_COLOUR = (0.62, 0.56, 0.45, 1)


def add_pads(world) -> None:
    """Add the movable pad bodies. Call once, before the Simulation is built.

    Each kind has a real pad, and there are three identical 'blank' discs that stand in for
    them until the reveal, so the player can't read the fly's choice from its target.
    """
    root = world.mjcf_root.worldbody
    for i in range(3):
        blank = root.add_body(name=f"blank_{i}", mocap=True, pos=(0, 0, HIDDEN_Z))
        _geom(blank, "cylinder", (PAD_RADIUS, 0.06, 0), (0, 0, 0.06), BLANK_COLOUR)
    for kind in KINDS:
        body = root.add_body(name=f"pad_{kind}", mocap=True, pos=(0, 0, HIDDEN_Z))
        if kind == "rock":      # a grey dome (a sphere sunk halfway into the floor)
            _geom(body, "sphere", (PAD_RADIUS * 0.9, 0, 0), (0, 0, 0), (0.45, 0.45, 0.5, 1))
        elif kind == "paper":   # a flat white sheet
            _geom(body, "box", (PAD_RADIUS, PAD_RADIUS, 0.06), (0, 0, 0.06), (0.95, 0.95, 0.9, 1))
        else:                   # two crossed blades
            for angle in (35.0, -35.0):
                _geom(body, "box", (PAD_RADIUS * 1.1, 0.35, 0.25), (0, 0, 0.25),
                      (0.75, 0.15, 0.2, 1), _quat_z(angle))


def random_layout(rng: np.random.Generator) -> dict[str, tuple[float, float]]:
    """A straight row of pads across the arena: random order, random distance ahead.

    The fly starts at (0, 0) facing +x, so the row is a line of constant x with the pads
    at y = -SPACING, 0, +SPACING.
    """
    kinds = list(KINDS)
    rng.shuffle(kinds)
    x = rng.uniform(*ROW_DISTANCE_RANGE)
    return {kind: (x, y) for kind, y in zip(kinds, (-SPACING, 0.0, SPACING))}


def _move(sim, body_name: str, x: float, y: float, z: float) -> None:
    mocap_id = sim.mj_model.body(body_name).mocapid[0]
    sim.mj_data.mocap_pos[mocap_id] = (x, y, z)


def place_pads(sim, layout: dict[str, tuple[float, float]], revealed: bool = False) -> None:
    """Put the pads in a layout. Call after every sim.reset(), which parks them all again.

    revealed=False shows identical blank discs; revealed=True shows the real pads.
    """
    for i, (kind, (x, y)) in enumerate(layout.items()):
        _move(sim, f"pad_{kind}", x, y, 0.0 if revealed else HIDDEN_Z)
        _move(sim, f"blank_{i}", x, y, HIDDEN_Z if revealed else 0.0)
