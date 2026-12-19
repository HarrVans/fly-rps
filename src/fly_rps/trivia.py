"""The four answer pads (A, B, C, D) for the trivia game."""
from __future__ import annotations

from flygym.utils.mjcf import GEOM_TYPES

from fly_rps.arena import PAD_RADIUS

LETTERS = ("A", "B", "C", "D")
ANSWER_X = 26.0                      # mm straight ahead of the fly's start (a long run-up)
# y is flipped so that A, B, C, D run left to right on screen from the fly's camera.
ANSWER_Y = {"A": 15.0, "B": 5.0, "C": -5.0, "D": -15.0}
COLOURS = {                          # (r, g, b) 0 to 1, also used for the buttons
    "A": (0.85, 0.20, 0.20),
    "B": (0.20, 0.40, 0.90),
    "C": (0.20, 0.70, 0.30),
    "D": (0.95, 0.80, 0.20),
}
HIDDEN_Z = -20.0


def add_answer_pads(world) -> None:
    """Add the four pads (flat discs). Call once, before the Simulation is built."""
    root = world.mjcf_root.worldbody
    for letter in LETTERS:
        body = root.add_body(name=f"ans_{letter}", mocap=True, pos=(0, 0, HIDDEN_Z))
        body.add_geom(type=GEOM_TYPES["cylinder"], size=(PAD_RADIUS, 0.06, 0), pos=(0, 0, 0.06),
                      rgba=(*COLOURS[letter], 1), contype=0, conaffinity=0)


def _move(sim, name: str, x: float, y: float, z: float) -> None:
    sim.mj_data.mocap_pos[sim.mj_model.body(name).mocapid[0]] = (x, y, z)


def place_answer_pads(sim) -> None:
    """Show the four pads in their places. Call after every sim.reset()."""
    for letter in LETTERS:
        _move(sim, f"ans_{letter}", ANSWER_X, ANSWER_Y[letter], 0.0)


def pad_xy(letter: str) -> tuple[float, float]:
    return ANSWER_X, ANSWER_Y[letter]
