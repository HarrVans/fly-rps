"""Where things on the floor appear on screen (the opposite of swat.screen_to_floor)."""
from __future__ import annotations

import math

import numpy as np

from fly_rps.fly_sim import CAMERA_FOVY, CAMERA_POS, CAMERA_TARGET, _look_at_axes


def floor_to_screen(x: float, y: float, z: float, width: int, height: int):
    """Pixel (px, py) of the world point (x, y, z) in mm, or None if it is behind the camera."""
    axes = _look_at_axes(CAMERA_POS, CAMERA_TARGET)
    right, up = np.array(axes[:3]), np.array(axes[3:])
    forward = np.cross(up, right)
    relative = np.array([x, y, z]) - np.array(CAMERA_POS)
    depth = float(relative @ forward)
    if depth <= 1e-6:
        return None
    half_h = math.tan(math.radians(CAMERA_FOVY) / 2)
    half_w = half_h * width / height
    ndc_x = float(relative @ right) / (depth * half_w)
    ndc_y = float(relative @ up) / (depth * half_h)
    return (ndc_x + 1) / 2 * width, (1 - ndc_y) / 2 * height
