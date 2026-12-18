"""Stage 1.1: render one picture of the fly from the arena camera.

Saves outputs/frame.png. Open it to check the camera angle.
"""
from pathlib import Path

import numpy as np
import pygame

from fly_rps.fly_sim import build_rig, grab_frame, reset, step

rig = build_rig(timestep=2e-4, control_every=10, camera_res=(540, 960))
reset(rig)

# Walk for half a second so the fly isn't just standing in its spawn pose.
for _ in range(round(0.5 / rig.dt_control)):
    step(rig, np.array([0.8, 0.8]))

frame = None
while frame is None:             # a frame only appears when one is due
    frame = grab_frame(rig)

out = Path("outputs")
out.mkdir(exist_ok=True)
# pygame wants (width, height, 3), numpy gives (height, width, 3), so swap the axes
pygame.image.save(pygame.surfarray.make_surface(frame.swapaxes(0, 1)), out / "frame.png")
print("Saved outputs/frame.png", frame.shape)
