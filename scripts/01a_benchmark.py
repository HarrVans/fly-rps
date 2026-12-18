"""Stage 1a: how fast does one fly simulate, with no drawing at all?

Compares three settings. 'x real time' above 1.0 means the simulation runs faster than
the clock, which is what a live game needs (and with two flies you need about 2.0).
"""
import time

import numpy as np

from fly_rps.fly_sim import build_rig, reset, step, thorax_xy

SIM_SECONDS = 1.0
WALK = np.array([0.8, 0.8])      # equal left/right drive = walk straight

# (physics timestep in s, controller updates once per this many physics steps)
CONFIGS = [(2e-4, 10), (2e-4, 20), (2e-4, 50), (3e-4, 20), (5e-4, 10)]
for timestep, control_every in CONFIGS:
    rig = build_rig(timestep, control_every)
    reset(rig)
    start = thorax_xy(rig)

    n = round(SIM_SECONDS / rig.dt_control)
    t0 = time.perf_counter()
    for _ in range(n):
        step(rig, WALK)
    wall = time.perf_counter() - t0

    moved = np.hypot(*(thorax_xy(rig) - start))
    print(
        f"timestep {timestep:g}s, controller every {control_every:2d} steps: "
        f"{SIM_SECONDS / wall:5.2f}x real time, fly moved {moved:4.1f} mm"
    )