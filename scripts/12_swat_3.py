"""Stage S3: a full game. You get 10 swings; count your hits. Space plays again.

Move the mouse to aim, click to swing. Esc or closing the window quits.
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
TIME_SCALE = 1.6
MAX_CATCHUP_S = 0.05
MAX_SWINGS = 10
STUN_S = 1.2                  # how long a hit fly stands still
MESSAGE_S = 1.5               # how long HIT / MISSED stays on screen

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("fly swat - click to swing")
font = pygame.font.SysFont("consolas", 26, bold=True)
big_font = pygame.font.SysFont("consolas", 64, bold=True)
clock = pygame.time.Clock()
dim = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
dim.fill((0, 0, 0, 150))

rig = build_rig(timestep=2e-4, control_every=10, camera_res=(HEIGHT, WIDTH))
turn_sign = calibrate_turn_sign(rig)
rng = np.random.default_rng()
brain = StandInBrain()


def sim_time() -> float:
    return rig.sim.mj_data.time


def new_game() -> None:
    """Put the fly back and clear the score."""
    global fly, swing, hits, swings_used, game_over, message, message_until, sim_zero, wall_zero
    reset(rig)
    fly = FlyBehaviour(rig, turn_sign, rng)
    swing, hits, swings_used, game_over = None, 0, 0, False
    message, message_until = "", 0.0
    sim_zero, wall_zero = sim_time(), time.perf_counter()


fly = swing = None
hits = swings_used = 0
game_over = False
message, message_until = "", 0.0
sim_zero = wall_zero = 0.0
new_game()
frame, running = None, True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            running = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE and game_over:
            new_game()
        elif (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and swing is None
              and swings_used < MAX_SWINGS):
            spot = screen_to_floor(*event.pos, WIDTH, HEIGHT)
            if spot is not None:
                swings_used += 1
                swing = {
                    "xy": spot, "start": sim_time(), "landed": False, "escaped": False,
                    "plan": brain.plan(spot, thorax_xy(rig), rng),     # <- the brain decides here
                }

    # Update the swatter objects for this moment.
    if swing is None:
        aiming = not game_over and swings_used < MAX_SWINGS
        show_aim(rig.sim, screen_to_floor(*pygame.mouse.get_pos(), WIDTH, HEIGHT) if aiming else None)
    else:
        show_aim(rig.sim, None)
        age = sim_time() - swing["start"]
        if age < SWING_S + IMPACT_HOLD_S:
            show_swatter(rig.sim, *swing["xy"], min(age / SWING_S, 1.0))
        else:
            hide_swatter(rig.sim)
            swing = None
            if swings_used >= MAX_SWINGS:
                game_over = True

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
        hud = font.render(f" Swings left {MAX_SWINGS - swings_used}   Hits {hits} ", True, (255, 255, 255), (0, 0, 0))
        screen.blit(hud, (10, 10))
        if sim_time() < message_until and not game_over:
            text = font.render(f" {message} ", True, (255, 255, 255), (0, 0, 0))
            screen.blit(text, text.get_rect(midtop=(WIDTH // 2, 10)))
        if game_over:
            screen.blit(dim, (0, 0))
            lines = [("GAME OVER", big_font, HEIGHT // 2 - 70),
                     (f"Hits: {hits} / {MAX_SWINGS}", big_font, HEIGHT // 2 + 10),
                     ("Space = play again    Esc = quit", font, HEIGHT // 2 + 90)]
            for string, f, y in lines:
                surface = f.render(string, True, (255, 255, 255))
                screen.blit(surface, surface.get_rect(center=(WIDTH // 2, y)))
        pygame.display.flip()
    clock.tick(120)

pygame.quit()
