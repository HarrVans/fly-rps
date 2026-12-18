"""Stage S1: aim and swing a looming swatter shadow. The fly just stands there for now.

Move the mouse to aim (yellow dot). Click to swing. Esc or closing the window quits.
"""
import time

import numpy as np
import pygame

from fly_rps.fly_sim import build_rig, grab_frame, reset, step
from fly_rps.swat import (IMPACT_HOLD_S, SWING_S, hide_swatter, screen_to_floor, show_aim,
                          show_swatter)

WIDTH, HEIGHT = 960, 540
TIME_SCALE = 0.8
MAX_CATCHUP_S = 0.05
STOP = np.array([0.0, 0.0])

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("fly swat - click to swing")
clock = pygame.time.Clock()

rig = build_rig(timestep=2e-4, control_every=10, camera_res=(HEIGHT, WIDTH))
reset(rig)


def sim_time() -> float:
    return rig.sim.mj_data.time


swing = None                      # (x, y, start_time) while a swing is under way
sim_zero, wall_zero = sim_time(), time.perf_counter()
frame, running = None, True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            running = False
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and swing is None:
            spot = screen_to_floor(*event.pos, WIDTH, HEIGHT)
            if spot is not None:
                swing = (spot[0], spot[1], sim_time())

    # Update the swatter objects for this moment.
    if swing is None:
        show_aim(rig.sim, screen_to_floor(*pygame.mouse.get_pos(), WIDTH, HEIGHT))
    else:
        show_aim(rig.sim, None)
        x, y, start = swing
        age = sim_time() - start
        if age < SWING_S:
            show_swatter(rig.sim, x, y, age / SWING_S)
        elif age < SWING_S + IMPACT_HOLD_S:
            show_swatter(rig.sim, x, y, 1.0)
        else:
            hide_swatter(rig.sim)
            swing = None

    # Advance the simulation so its clock follows the real clock (scaled).
    target_time = sim_zero + (time.perf_counter() - wall_zero) * TIME_SCALE
    stop_at = min(target_time, sim_time() + MAX_CATCHUP_S)
    while sim_time() < stop_at:
        step(rig, STOP)
        new = grab_frame(rig)
        if new is not None:
            frame = new
    if sim_time() < target_time - 1e-9:
        wall_zero += (target_time - sim_time()) / TIME_SCALE

    if frame is not None:
        pygame.surfarray.blit_array(screen, frame.swapaxes(0, 1))
        pygame.display.flip()
    clock.tick(120)

pygame.quit()
