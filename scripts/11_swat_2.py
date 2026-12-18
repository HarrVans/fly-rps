"""Stage S2: the fly wanders about and tries to escape your swatter (stand-in brain).

Move the mouse to aim, click to swing. A swat that lands on the fly is a HIT.
Esc or closing the window quits.
"""
import time

import numpy as np
import pygame

from fly_rps.behaviour import FlyBehaviour
from fly_rps.brain import StandInBrain
from fly_rps.fly_sim import build_rig, grab_frame, reset, step, thorax_xy
from fly_rps.pilot import calibrate_turn_sign
from fly_rps.swat import (IMPACT_HOLD_S, R_END, SWING_S, hide_swatter, screen_to_floor,
                          show_aim, show_swatter)

WIDTH, HEIGHT = 960, 540
TIME_SCALE = 0.8
MAX_CATCHUP_S = 0.05
STUN_S = 1.2                  # how long a hit fly stands still
MESSAGE_S = 1.5               # how long HIT / MISSED stays on screen

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("fly swat - click to swing")
font = pygame.font.SysFont("consolas", 26, bold=True)
clock = pygame.time.Clock()

rig = build_rig(timestep=2e-4, control_every=10, camera_res=(HEIGHT, WIDTH))
turn_sign = calibrate_turn_sign(rig)
rng = np.random.default_rng()
brain = StandInBrain()
reset(rig)
fly = FlyBehaviour(rig, turn_sign, rng)


def sim_time() -> float:
    return rig.sim.mj_data.time


swing = None             # dict while a swing is under way
hits = misses = 0
message, message_until = "", 0.0
sim_zero, wall_zero = sim_time(), time.perf_counter()
frame, running = None, True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            running = False
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and swing is None:
            spot = screen_to_floor(*event.pos, WIDTH, HEIGHT)
            if spot is not None:
                swing = {
                    "xy": spot, "start": sim_time(), "landed": False, "escaped": False,
                    "plan": brain.plan(spot, thorax_xy(rig), rng),     # <- the brain decides here
                }

    # Update the swatter objects for this moment.
    if swing is None:
        show_aim(rig.sim, screen_to_floor(*pygame.mouse.get_pos(), WIDTH, HEIGHT))
    else:
        show_aim(rig.sim, None)
        age = sim_time() - swing["start"]
        if age < SWING_S + IMPACT_HOLD_S:
            show_swatter(rig.sim, *swing["xy"], min(age / SWING_S, 1.0))
        else:
            hide_swatter(rig.sim)
            swing = None

    # Advance the simulation so its clock follows the real clock (scaled).
    target_time = sim_zero + (time.perf_counter() - wall_zero) * TIME_SCALE
    stop_at = min(target_time, sim_time() + MAX_CATCHUP_S)
    while sim_time() < stop_at:
        now = sim_time()
        if swing is not None:
            age = now - swing["start"]
            plan = swing["plan"]
            if plan is not None and not swing["escaped"] and age >= plan.delay:
                fly.start_escape(plan.direction, now)
                swing["escaped"] = True
            if not swing["landed"] and age >= SWING_S:
                swing["landed"] = True
                if np.max(np.abs(thorax_xy(rig) - np.array(swing["xy"]))) < R_END:    # inside the square
                    hits += 1
                    fly.stun(now, STUN_S)
                    message = "HIT!"
                else:
                    misses += 1
                    message = "MISSED"
                message_until = now + MESSAGE_S
        step(rig, fly.signal(now))
        new = grab_frame(rig)
        if new is not None:
            frame = new
    if sim_time() < target_time - 1e-9:
        wall_zero += (target_time - sim_time()) / TIME_SCALE

    if frame is not None:
        pygame.surfarray.blit_array(screen, frame.swapaxes(0, 1))
        score = font.render(f" Hits {hits}   Misses {misses} ", True, (255, 255, 255), (0, 0, 0))
        screen.blit(score, (10, 10))
        if sim_time() < message_until:
            text = font.render(f" {message} ", True, (255, 255, 255), (0, 0, 0))
            screen.blit(text, text.get_rect(midtop=(WIDTH // 2, 10)))
        pygame.display.flip()
    clock.tick(120)

pygame.quit()
