"""Stage 1.2: how much does drawing slow the simulation down?

Same walk each time. 'x real time' above 1.0 means the sim keeps up with the clock.
"""
import time

import numpy as np

from fly_rps.fly_sim import build_rig, grab_frame, reset, step

SIM_SECONDS = 2.0
WALK = np.array([0.8, 0.8])

# (physics timestep, controller every N steps, camera (height, width) or None = no drawing)
CONFIGS = [
    (2e-4, 10, None),
    (2e-4, 10, (360, 640)),
    (2e-4, 10, (540, 960)),
    (2e-4, 20, (540, 960)),
]

for timestep, control_every, res in CONFIGS:
    rig = build_rig(timestep, control_every, camera_res=res)
    reset(rig)
    n = round(SIM_SECONDS / rig.dt_control)
    frames = 0
    t0 = time.perf_counter()
    for _ in range(n):
        step(rig, WALK)
        if res is not None and grab_frame(rig) is not None:
            frames += 1
    wall = time.perf_counter() - t0
    label = "no drawing" if res is None else f"{res[1]}x{res[0]}"
    print(
        f"timestep {timestep:g}s, controller every {control_every:2d}, {label:>10}: "
        f"{SIM_SECONDS / wall:4.2f}x real time, {frames / wall:4.1f} frames/s drawn"
    )
