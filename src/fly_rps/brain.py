"""The fly's brain, as the game sees it.

The game asks one question when you swing: 'will the fly escape, and if so, when and which
way?' Right now a simple stand-in rule answers. Later this file will answer from the real
connectome results, and nothing else in the game has to change.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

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
