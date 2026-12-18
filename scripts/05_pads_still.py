"""Stage 2.1: draw the three pads in a random layout and save a picture.

Run it a few times with different numbers to see different layouts:
    uv run python scripts\05_pads_still.py 1
"""
import sys
from pathlib import Path

import numpy as np
import pygame

from fly_rps.arena import place_pads, random_layout
from fly_rps.fly_sim import build_rig, grab_frame, reset, step

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
rig = build_rig(timestep=2e-4, control_every=10, camera_res=(540, 960))
reset(rig)
layout = random_layout(np.random.default_rng(seed))
place_pads(rig.sim, layout)
for kind, (x, y) in layout.items():
    print(f"{kind:9s} at x={x:5.1f} mm, y={y:5.1f} mm")

step(rig, np.array([0.0, 0.0]))        # let the world settle for one step
frame = None
while frame is None:
    frame = grab_frame(rig)

out = Path("outputs")
out.mkdir(exist_ok=True)
pygame.image.save(pygame.surfarray.make_surface(frame.swapaxes(0, 1)), out / f"pads_{seed}.png")
print(f"Saved outputs/pads_{seed}.png")
