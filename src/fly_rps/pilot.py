"""Steering: turn a target position into the [left, right] drive for the fly."""
from __future__ import annotations

import math

import numpy as np

from fly_rps.fly_sim import FlyRig, reset, step, thorax_xy

BASE_DRIVE = 0.8          # equal left/right drive walks straight
MAX_TURN = 0.4            # most we add to one side and take from the other
GAIN = 1.5                # turn strength per radian of heading error


def wrap(angle: float) -> float:
    """Wrap an angle in radians to [-pi, pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def yaw(rig: FlyRig) -> float:
    """Which way the fly faces on the floor, in radians (0 = +x, positive = turning left)."""
    w, x, y, z = rig.sim.get_body_rotations(rig.fly.name)[rig.thorax_idx]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def calibrate_turn_sign(rig: FlyRig) -> float:
    """Find out which way a stronger left drive turns the fly, instead of assuming it.

    Returns +1 or -1, the number to multiply the turn command by.
    """
    reset(rig)
    start = yaw(rig)
    for _ in range(round(0.3 / rig.dt_control)):
        step(rig, [BASE_DRIVE + MAX_TURN, BASE_DRIVE - MAX_TURN])
    turned_left = wrap(yaw(rig) - start) > 0
    return 1.0 if turned_left else -1.0      # sign that makes a positive command turn left


def steer(rig: FlyRig, target_xy, turn_sign: float,
          base: float = BASE_DRIVE, max_turn: float = MAX_TURN) -> np.ndarray:
    """Drive signal that heads the fly toward target_xy.

    base is the forward drive (bigger = faster walking) and max_turn the most that is added
    to one side and taken from the other. Keep base +/- max_turn between about 0.4 and 1.2.
    """
    to_target = np.asarray(target_xy) - thorax_xy(rig)
    error = wrap(math.atan2(to_target[1], to_target[0]) - yaw(rig))
    turn = turn_sign * float(np.clip(GAIN * error, -max_turn, max_turn))
    return np.array([base + turn, base - turn])
