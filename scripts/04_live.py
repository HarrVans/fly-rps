"""Stage 1.3: the fly walking in a live window.

Esc or closing the window quits. R resets the fly. It also resets itself every 5 seconds
of simulated time, which tests that resetting works without rebuilding anything.
Optional: add a number of seconds to quit automatically, e.g.  04_live.py 20
"""
import sys
import time

import numpy as np
import pygame

from fly_rps.fly_sim import build_rig, grab_frame, reset, step

WIDTH, HEIGHT = 960, 540
WALK = np.array([0.8, 0.8])
AUTO_RESET_S = 5.0          # simulated seconds between automatic resets
MAX_CATCHUP_S = 0.05        # most sim time we advance per screen update
TIME_SCALE = 0.8     # 1.0 = real time, 0.5 = half speed
quit_after = float(sys.argv[1]) if len(sys.argv) > 1 else None

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("fly-rps")
clock = pygame.time.Clock()

rig = build_rig(timestep=2e-4, control_every=10, camera_res=(HEIGHT, WIDTH))
reset(rig)


def sim_time() -> float:
    return rig.sim.mj_data.time


sim_zero = sim_time()           # sim clock right after a reset
wall_zero = time.perf_counter()  # wall clock at the same moment
speed_check = (time.perf_counter(), sim_time())
speed = 0.0
resets = 0
running = True
started = time.perf_counter()

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            running = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
            sim_zero = -1.0     # force a reset below

    if quit_after is not None and time.perf_counter() - started > quit_after:
        running = False

    if sim_zero < 0 or sim_time() - sim_zero > AUTO_RESET_S:
        reset(rig)
        sim_zero, wall_zero = sim_time(), time.perf_counter()
        speed_check = (wall_zero, sim_zero)     # the sim clock jumped back, so restart the speed measurement
        resets += 1

    # Advance the simulation so its clock follows the real clock.
    target = sim_zero + (time.perf_counter() - wall_zero) * TIME_SCALE    
    stop = min(target, sim_time() + MAX_CATCHUP_S)
    frame = None
    while sim_time() < stop:
        step(rig, WALK)
        new = grab_frame(rig)
        if new is not None:
            frame = new
    if sim_time() < target - 1e-9:
        # We can't keep up: let the fly run in slow motion instead of falling ever further behind.
        wall_zero += (target - sim_time())

    if frame is not None:
        pygame.surfarray.blit_array(screen, frame.swapaxes(0, 1))
        pygame.display.flip()

    now = time.perf_counter()
    if now - speed_check[0] > 1.0:
        speed = (sim_time() - speed_check[1]) / (now - speed_check[0])
        speed_check = (now, sim_time())
        pygame.display.set_caption(f"fly-rps | {clock.get_fps():.0f} loops/s | sim speed {speed:.2f}x")
    clock.tick(120)

pygame.quit()
print(f"Finished. Last measured sim speed: {speed:.2f}x real time, {resets} resets")
