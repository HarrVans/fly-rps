"""The fly's brain, as the game sees it.

The game asks one question when you swing: 'will the fly escape, and if so, when and which
way?' Right now a simple stand-in rule answers. Later this file will answer from the real
connectome results, and nothing else in the game has to change.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Escape:
    delay: float        # seconds after the swing starts until the fly starts running
    direction: float    # radians, the compass direction on the floor it runs toward


class StandInBrain:
    """Placeholder: reacts if the shadow starts close enough, a fraction of a second later."""

    DETECT_RANGE = 11.0     # mm; shadows that start farther away are ignored
    BASE_DELAY = 0.04       # seconds
    DELAY_JITTER = 0.04     # seconds of random extra delay
    DIRECTION_JITTER = 35.0  # degrees of random error in the escape direction

    def plan(self, swing_xy, fly_xy, rng: np.random.Generator) -> Escape | None:
        away = np.asarray(fly_xy, float) - np.asarray(swing_xy, float)
        if np.hypot(*away) > self.DETECT_RANGE:
            return None
        direction = math.atan2(away[1], away[0])
        direction += math.radians(rng.uniform(-self.DIRECTION_JITTER, self.DIRECTION_JITTER))
        return Escape(self.BASE_DELAY + rng.uniform(0, self.DELAY_JITTER), direction)

    def plan_hover(self, hover_xy, fly_xy, rng: np.random.Generator) -> Escape | None:
        """The swatter's shadow is hovering (not swinging). Close shadows alarm the fly."""
        away = np.asarray(fly_xy, float) - np.asarray(hover_xy, float)
        if np.hypot(*away) > 4.0:
            return None
        direction = math.atan2(away[1], away[0]) + math.radians(rng.uniform(-35, 35))
        return Escape(0.25 + rng.uniform(0, 0.15), direction)


class RealBrain:
    """Answers from the real fly connectome.

    assets/brain_table.npz was made by running the whole-brain model (FlyWire, Shiu et al.
    leaky integrate-and-fire model) with a looming input that grows like our swatter shadow.
    For each distance from the fly to where the swatter lands, it holds 16 sampled delays
    until a giant fiber fires. Each swing picks one sample, so the same swing can get
    different answers, as in the brain model.

    Our own choices (not from the paper): how a shadow turns into looming-neuron activity
    (see make_table.py), and that the fly runs directly away from the shadow.
    The table assumes the swatter in swat.py (0.3 s swing, shadow 1.4 to 3.2 mm half-width).
    """

    MAX_DISTANCE = 12.5          # mm; farther than this the shadow is too small to matter
    DIRECTION_JITTER = 35.0      # degrees of random error in the escape direction

    def __init__(self, path: str | Path | None = None):
        if path is None:
            path = Path(__file__).resolve().parents[2] / "assets" / "brain_table.npz"
        data = np.load(path)
        self.distances = data["distances_mm"]
        self.delays = data["delays_s"]          # shape: (distances, samples); NaN = no escape
        # Delays for a shadow that just hovers there (older table files do not have these).
        self.hover_delays = data["hover_delays_s"] if "hover_delays_s" in data.files else None

    def _lookup(self, table, shadow_xy, fly_xy, rng: np.random.Generator) -> Escape | None:
        away = np.asarray(fly_xy, float) - np.asarray(shadow_xy, float)
        distance = float(np.hypot(*away))
        if table is None or distance > self.MAX_DISTANCE:
            return None
        sample = table[:, rng.integers(table.shape[1])]
        delay = float(np.interp(distance, self.distances, sample))
        if math.isnan(delay):
            return None
        direction = math.atan2(away[1], away[0])
        direction += math.radians(rng.uniform(-self.DIRECTION_JITTER, self.DIRECTION_JITTER))
        return Escape(delay, direction)

    def plan(self, swing_xy, fly_xy, rng: np.random.Generator) -> Escape | None:
        """The swatter is swinging down to swing_xy."""
        return self._lookup(self.delays, swing_xy, fly_xy, rng)

    def plan_hover(self, hover_xy, fly_xy, rng: np.random.Generator) -> Escape | None:
        """The swatter's shadow is hovering at hover_xy (not swinging)."""
        return self._lookup(self.hover_delays, hover_xy, fly_xy, rng)
