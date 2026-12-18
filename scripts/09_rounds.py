"""Stage 4.1: full rounds. Hidden pads, both lock in, reveal, score, next round.

Esc or closing the window quits. Optional: add a number of seconds to quit automatically.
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
BEATS = {"rock": "scissors", "scissors": "paper", "paper": "rock"}   # key beats value

TIME_SCALE = 0.8            # 1.0 = real time
MAX_CATCHUP_S = 0.05        # most sim time we advance per screen update
DWELL_S = 0.5               # fly must stay on the pad this long to be "locked in"
TIME_LIMIT_S = 10.0         # give up walking after this long
REVEAL_S = 3.0              # how long the result stays up
STOP = np.array([0.0, 0.0])  # zero drive = stand still
quit_after = float(sys.argv[1]) if len(sys.argv) > 1 else None

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("fly-rps")
font = pygame.font.SysFont("consolas", 22)
big_font = pygame.font.SysFont("consolas", 34, bold=True)
arena_surface = pygame.Surface((ARENA_W, HEIGHT))
clock = pygame.time.Clock()

rig = build_rig(timestep=2e-4, control_every=10, camera_res=(HEIGHT, ARENA_W))
turn_sign = calibrate_turn_sign(rig)
rng = np.random.default_rng(None)       # different every run


def sim_time() -> float:
    return rig.sim.mj_data.time


def outcome(player: str, fly: str) -> str:
    if player == fly:
        return "draw"
    return "player" if BEATS[player] == fly else "fly"


# ---- round state (changed by start_round and the main loop) ----
layout, fly_choice, fly_target = {}, "", (0.0, 0.0)
player_choice = None
fly_locked = False
on_pad_for = 0.0
phase = "play"                  # "play" -> "reveal" -> next round
phase_start = 0.0
result = ""
score = {"player": 0, "fly": 0}
sim_zero, wall_zero = 0.0, 0.0


def start_round() -> None:
    global layout, fly_choice, fly_target, player_choice, fly_locked, on_pad_for
    global phase, phase_start, sim_zero, wall_zero
    reset(rig)
    layout = random_layout(rng)
    place_pads(rig.sim, layout, revealed=False)
    fly_choice = str(rng.choice(list(layout)))
    fly_target = layout[fly_choice]
    player_choice, fly_locked, on_pad_for = None, False, 0.0
    phase, phase_start = "play", sim_time()
    sim_zero, wall_zero = sim_time(), time.perf_counter()


start_round()
frame = None
running, started = True, time.perf_counter()

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            running = False
        elif (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
              and phase == "play" and player_choice is None):
            for name, (rect, _) in BUTTONS.items():
                if rect.collidepoint(event.pos):
                    player_choice = name
    if quit_after is not None and time.perf_counter() - started > quit_after:
        running = False

    # Advance the simulation so its clock follows the real clock (scaled).
    target_time = sim_zero + (time.perf_counter() - wall_zero) * TIME_SCALE
    stop_at = min(target_time, sim_time() + MAX_CATCHUP_S)
    while sim_time() < stop_at:
        if phase == "play" and not fly_locked:
            step(rig, steer(rig, fly_target, turn_sign))
            close = np.hypot(*(thorax_xy(rig) - fly_target)) < PAD_RADIUS
            on_pad_for = on_pad_for + rig.dt_control if close else 0.0
            if on_pad_for >= DWELL_S or sim_time() - phase_start > TIME_LIMIT_S:
                fly_locked = True
        else:
            step(rig, STOP)
        new = grab_frame(rig)
        if new is not None:
            frame = new
    if sim_time() < target_time - 1e-9:
        wall_zero += (target_time - sim_time()) / TIME_SCALE    # can't keep up: slow motion

    # Round logic.
    if phase == "play" and fly_locked and player_choice is not None:
        result = outcome(player_choice, fly_choice)
        if result != "draw":
            score[result] += 1
        place_pads(rig.sim, layout, revealed=True)
        phase, phase_start = "reveal", sim_time()
    elif phase == "reveal" and sim_time() - phase_start > REVEAL_S:
        start_round()

    # Draw.
    if frame is not None:
        pygame.surfarray.blit_array(arena_surface, frame.swapaxes(0, 1))
        if phase == "reveal":
            verdict = {"player": "YOU WIN", "fly": "FLY WINS", "draw": "DRAW"}[result]
            banner = f"You: {player_choice.upper()}   Fly: {fly_choice.upper()}   {verdict}"
            text = big_font.render(banner, True, (255, 255, 255), (0, 0, 0))
            arena_surface.blit(text, text.get_rect(midbottom=(ARENA_W // 2, HEIGHT - 20)))
        screen.blit(arena_surface, (0, 0))

    screen.fill((25, 25, 30), (ARENA_W, 0, PANEL_W, HEIGHT))
    screen.blit(font.render(f"YOU {score['player']} - {score['fly']} FLY", True, (255, 255, 255)), (ARENA_W + 30, 20))
    heading = "YOU CHOSE" if player_choice else "YOUR MOVE"
    screen.blit(font.render(heading, True, (255, 255, 255)), (ARENA_W + 30, 70))
    mouse = pygame.mouse.get_pos()
    for name, (rect, colour) in BUTTONS.items():
        hovered = rect.collidepoint(mouse) and player_choice is None and phase == "play"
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
print(f"Final score: you {score['player']} - {score['fly']} fly")
