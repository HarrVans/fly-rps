"""The swatter: a dark square shadow on the floor that grows as it 'comes down', plus an aim marker.

Like the pads, these are movable non-colliding bodies. The shadow is a stack of discs of
growing size; showing one at a time makes it grow.
"""
from __future__ import annotations

import math

import numpy as np
from flygym.utils.mjcf import GEOM_TYPES

N_SIZES = 14              # number of shadow sizes between start and end
R_START = 1.4             # mm; half the shadow's width while hovering, and when a swing begins
R_END = 3.2               # mm; half the shadow's width when it lands (so it is 6.4 mm across)
SWING_S = 0.3             # seconds from start of swing to landing
IMPACT_HOLD_S = 0.25      # seconds the landed swatter stays down
HIDDEN_Z = -20.0
SHADOW_RGBA = (0.04, 0.04, 0.06, 0.9)
AIM_RGBA = (0.95, 0.75, 0.1, 1)


def shadow_radius(i: int) -> float:
    """Half-width of shadow number i. Grows slowly at first and quickly at the end, like an
    approaching object."""
    return R_START + (R_END - R_START) * (i / (N_SIZES - 1)) ** 2


def add_swatter(world) -> None:
    """Add the shadow discs and the aim marker. Call once, before the Simulation is built."""
    root = world.mjcf_root.worldbody
    for i in range(N_SIZES):
        body = root.add_body(name=f"swat_{i}", mocap=True, pos=(0, 0, HIDDEN_Z))
        body.add_geom(type=GEOM_TYPES["box"], size=(shadow_radius(i), shadow_radius(i), 0.02),
                      pos=(0, 0, 0.04), rgba=SHADOW_RGBA, contype=0, conaffinity=0)
    aim = root.add_body(name="swat_aim", mocap=True, pos=(0, 0, HIDDEN_Z))
    aim.add_geom(type=GEOM_TYPES["cylinder"], size=(0.6, 0.02, 0), pos=(0, 0, 0.04),
                 rgba=AIM_RGBA, contype=0, conaffinity=0)


def _move(sim, name: str, x: float, y: float, z: float) -> None:
    sim.mj_data.mocap_pos[sim.mj_model.body(name).mocapid[0]] = (x, y, z)


def hide_swatter(sim) -> None:
    for i in range(N_SIZES):
        _move(sim, f"swat_{i}", 0.0, 0.0, HIDDEN_Z)


def show_swatter(sim, x: float, y: float, progress: float) -> None:
    """Show the shadow at (x, y). progress runs from 0 (just started) to 1 (landed)."""
    hide_swatter(sim)
    i = int(round(min(max(progress, 0.0), 1.0) * (N_SIZES - 1)))
    _move(sim, f"swat_{i}", x, y, 0.0)


def show_aim(sim, xy) -> None:
    if xy is None:
        _move(sim, "swat_aim", 0.0, 0.0, HIDDEN_Z)
    else:
        _move(sim, "swat_aim", xy[0], xy[1], 0.0)


def screen_to_floor(px: float, py: float, width: int, height: int):
    """Which spot on the floor (x, y in mm) is under screen pixel (px, py)?

    Returns None if the pixel is above the horizon. Uses the same camera as the renderer.
    """
    from fly_rps.fly_sim import CAMERA_FOVY, CAMERA_POS, CAMERA_TARGET, _look_at_axes

    axes = _look_at_axes(CAMERA_POS, CAMERA_TARGET)
    right, up = np.array(axes[:3]), np.array(axes[3:])
    forward = np.cross(up, right)
    half_h = math.tan(math.radians(CAMERA_FOVY) / 2)
    half_w = half_h * width / height
    ndc_x = 2 * px / width - 1
    ndc_y = 1 - 2 * py / height
    direction = forward + right * ndc_x * half_w + up * ndc_y * half_h
    if direction[2] >= -1e-9:
        return None
    t = -CAMERA_POS[2] / direction[2]
    hit = np.array(CAMERA_POS) + t * direction
    return float(hit[0]), float(hit[1])
