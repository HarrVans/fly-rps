"""Stage 3.1: the fly rounds from 2.2, plus a panel with three buttons for the player to click.

Esc or closing the window quits. Optional: add a number of seconds to quit automatically.
(The target name shown on screen is for debugging; the real game will hide it.)
"""
import sys
import time

import numpy as np
import pygame

from fly_rps.arena import PAD_RADIUS, place_pads, random_layout
from fly_rps.fly_sim import build_rig, grab_frame, reset, step, thorax_xy
from fly_rps.pilot import calibrate_turn_sign, steer

ARENA_W, HEIGHT = 960, 540
PANEL_W = 320
WIDTH = ARENA_W + PANEL_W
BUTTONS = {          # name: (rectangle, colour)
    "rock": (pygame.Rect(ARENA_W + 30, 110, 260, 110), (120, 120, 130)),
    "paper": (pygame.Rect(ARENA_W + 30, 240, 260, 110), (230, 230, 220)),
    "scissors": (pygame.Rect(ARENA_W + 30, 370, 260, 110), (200, 40, 50)),
}
TIME_SCALE = 0.8            # 1.0 = real time
MAX_CATCHUP_S = 0.05        # most sim time we advance per screen update
DWELL_S = 0.5               # fly must stay on the pad this long to be "locked in"
TIME_LIMIT_S = 10.0         # give up walking after this long
HOLD_S = 1.5                # how long to stand on the pad before the next round
STOP = np.array([0.0, 0.0])  # zero drive = stand still
quit_after = float(sys.argv[1]) if len(sys.argv) > 1 else None

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("fly-rps")
font = pygame.font.SysFont("consolas", 22)
big_font = pygame.font.SysFont("consolas", 34, bold=True)
arena_surface = pygame.Surface((ARENA_W, HEIGHT))
player_choice = None
clock = pygame.time.Clock()

rig = build_rig(timestep=2e-4, control_every=10, camera_res=(HEIGHT, ARENA_W))
turn_sign = calibrate_turn_sign(rig)
rng = np.random.default_rng(1)


def sim_time() -> float:
    return rig.sim.mj_data.time


def new_round():
    """Reset the fly, shuffle the pads, and pick the fly's target at random."""
    reset(rig)
    layout = random_layout(rng)
    place_pads(rig.sim, layout)
    choice = str(rng.choice(list(layout)))
    return choice, layout[choice]


choice, target = new_round()
state, state_start = "walking", sim_time()      # walking -> holding -> (next round)
on_pad_for = 0.0
sim_zero, wall_zero = sim_time(), time.perf_counter()
frame = None
rounds, running, started = 0, True, time.perf_counter()

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            running = False
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and player_choice is None:
            for name, (rect, _) in BUTTONS.items():
                if rect.collidepoint(event.pos):
                    player_choice = name
    if quit_after is not None and time.perf_counter() - started > quit_after:
        running = False

    target_time = sim_zero + (time.perf_counter() - wall_zero) * TIME_SCALE
    stop_at = min(target_time, sim_time() + MAX_CATCHUP_S)
    new_round_started = False
    while sim_time() < stop_at:
        if state == "walking":
            step(rig, steer(rig, target, turn_sign))
            on_pad = np.hypot(*(thorax_xy(rig) - target)) < PAD_RADIUS
            on_pad_for = on_pad_for + rig.dt_control if on_pad else 0.0
            if on_pad_for >= DWELL_S or sim_time() - state_start > TIME_LIMIT_S:
                state, state_start = "holding", sim_time()
        else:
            step(rig, STOP)
            if sim_time() - state_start > HOLD_S:
                rounds += 1
                choice, target = new_round()
                player_choice = None
                state, state_start, on_pad_for = "walking", sim_time(), 0.0
                sim_zero, wall_zero = sim_time(), time.perf_counter()
                new_round_started = True
                break
        new = grab_frame(rig)
        if new is not None:
            frame = new
    if not new_round_started and sim_time() < target_time - 1e-9:
        wall_zero += (target_time - sim_time()) / TIME_SCALE    # can't keep up: slow motion

    if frame is not None:
        pygame.surfarray.blit_array(arena_surface, frame.swapaxes(0, 1))
        label = f"round {rounds + 1}   fly target: {choice}   {'LOCKED IN' if state == 'holding' else 'walking'}"
        arena_surface.blit(font.render(label, True, (255, 255, 255), (0, 0, 0)), (10, 10))
        screen.blit(arena_surface, (0, 0))

    screen.fill((25, 25, 30), (ARENA_W, 0, PANEL_W, HEIGHT))
    heading = "YOU CHOSE" if player_choice else "YOUR MOVE"
    screen.blit(font.render(heading, True, (255, 255, 255)), (ARENA_W + 30, 40))
    mouse = pygame.mouse.get_pos()
    for name, (rect, colour) in BUTTONS.items():
        hovered = rect.collidepoint(mouse) and player_choice is None
        faded = player_choice is not None and player_choice != name
        fill = tuple(c // 3 for c in colour) if faded else colour
        pygame.draw.rect(screen, fill, rect, border_radius=14)
        if hovered or player_choice == name:
            pygame.draw.rect(screen, (255, 220, 60), rect, width=5, border_radius=14)
        text_colour = (20, 20, 20) if name == "paper" else (255, 255, 255)
        text = big_font.render(name.upper(), True, text_colour)
        screen.blit(text, text.get_rect(center=rect.center))
    pygame.display.flip()
    clock.tick(120)

pygame.quit()
print(f"Finished after {rounds} completed rounds")
