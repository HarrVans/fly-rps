"""Trivia T1: four answer pads, and the fly walks to one at random, round after round.

(The letter the fly chose is shown at the top for checking; the real game will hide it.)
Esc or closing the window quits.
"""
import time

import numpy as np
import pygame

from fly_rps.arena import PAD_RADIUS
from fly_rps.fly_sim import build_rig, grab_frame, reset, step, thorax_xy
from fly_rps.pilot import calibrate_turn_sign, steer
from fly_rps.trivia import COLOURS, LETTERS, pad_xy, place_answer_pads
from fly_rps.view import floor_to_screen

WIDTH, HEIGHT = 960, 540
TIME_SCALE = 1.0
MAX_CATCHUP_S = 0.05
DWELL_S = 0.5               # fly must stay on the pad this long to be "locked in"
TIME_LIMIT_S = 10.0
HOLD_S = 1.5                # how long it stands on the pad before the next round
STOP = np.array([0.0, 0.0])

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("fly trivia")
font = pygame.font.SysFont("consolas", 22, bold=True)
letter_font = pygame.font.SysFont("consolas", 54, bold=True)
clock = pygame.time.Clock()

rig = build_rig(timestep=2e-4, control_every=10, camera_res=(HEIGHT, WIDTH))
turn_sign = calibrate_turn_sign(rig)
rng = np.random.default_rng()


def sim_time() -> float:
    return rig.sim.mj_data.time


def new_round():
    global state, state_start, on_pad_for, sim_zero, wall_zero
    reset(rig)
    place_answer_pads(rig.sim)
    state, state_start, on_pad_for = "walking", sim_time(), 0.0
    sim_zero, wall_zero = sim_time(), time.perf_counter()
    return str(rng.choice(LETTERS))


state, state_start, on_pad_for = "walking", 0.0, 0.0
sim_zero = wall_zero = 0.0
choice = new_round()
rounds, frame, running = 0, None, True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            running = False

    target_time = sim_zero + (time.perf_counter() - wall_zero) * TIME_SCALE
    stop_at = min(target_time, sim_time() + MAX_CATCHUP_S)
    new_round_started = False
    while sim_time() < stop_at:
        if state == "walking":
            step(rig, steer(rig, pad_xy(choice), turn_sign))
            close = np.hypot(*(thorax_xy(rig) - pad_xy(choice))) < PAD_RADIUS
            on_pad_for = on_pad_for + rig.dt_control if close else 0.0
            if on_pad_for >= DWELL_S or sim_time() - state_start > TIME_LIMIT_S:
                state, state_start = "holding", sim_time()
        else:
            step(rig, STOP)
            if sim_time() - state_start > HOLD_S:
                rounds += 1
                choice = new_round()
                new_round_started = True
                break
        new = grab_frame(rig)
        if new is not None:
            frame = new
    if not new_round_started and sim_time() < target_time - 1e-9:
        wall_zero += (target_time - sim_time()) / TIME_SCALE

    if frame is not None:
        pygame.surfarray.blit_array(screen, frame.swapaxes(0, 1))
        for letter in LETTERS:                       # letters floating just above each pad
            x, y = pad_xy(letter)
            pos = floor_to_screen(x, y, 2.5, WIDTH, HEIGHT)
            if pos is not None:
                text = letter_font.render(letter, True, (255, 255, 255))
                outline = letter_font.render(letter, True, (0, 0, 0))
                rect = text.get_rect(center=pos)
                for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                    screen.blit(outline, rect.move(dx, dy))
                screen.blit(text, rect)
        label = f"round {rounds + 1}   fly picked: {choice}   {'LOCKED IN' if state == 'holding' else 'walking'}"
        screen.blit(font.render(f" {label} ", True, (255, 255, 255), (0, 0, 0)), (10, 10))
        pygame.display.flip()
    clock.tick(120)

pygame.quit()
