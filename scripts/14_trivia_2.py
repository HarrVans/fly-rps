"""Trivia: a full game. 10 questions, you and the fly both answer, most correct wins.

The fly walks to a random pad. Click A, B, C or D to lock in your answer.
When you have both answered, the right pad lights up. Space = next question / play again.
Questions come from assets/questions.json (edit that file to change them).
Esc or closing the window quits.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import pygame

from fly_rps.arena import PAD_RADIUS
from fly_rps.behaviour import FlyBehaviour
from fly_rps.fly_sim import build_rig, grab_frame, reset, step, thorax_xy
from fly_rps.pilot import calibrate_turn_sign, steer
from fly_rps.trivia import COLOURS, LETTERS, pad_xy, place_answer_pads
from fly_rps.view import floor_to_screen

ARENA_W, HEIGHT = 960, 540
PANEL_W = 380
WIDTH = ARENA_W + PANEL_W
TIME_SCALE = 1.0
MAX_CATCHUP_S = 0.05
DWELL_S = 0.5               # fly must stay on the pad this long to be "locked in"
TIME_LIMIT_S = 10.0         # fly gives up walking after this long
REVEAL_S = 4.0              # the result stays up this long (or press Space)
WANDER_S = (2.0, 5.0)       # seconds the fly wanders before heading for an answer
CHANGE_MIND_CHANCE = 0.2    # chance it switches to a different pad when halfway there
STOP = np.array([0.0, 0.0])

questions_path = Path(__file__).resolve().parents[1] / "assets" / "questions.json"
all_questions = json.loads(questions_path.read_text(encoding="utf-8"))
TOTAL = len(all_questions)

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.SCALED | pygame.RESIZABLE)
pygame.display.set_caption("fly trivia")
font = pygame.font.SysFont("consolas", 22, bold=True)
small_font = pygame.font.SysFont("consolas", 19, bold=True)
question_font = pygame.font.SysFont("consolas", 28, bold=True)
letter_font = pygame.font.SysFont("consolas", 54, bold=True)
big_font = pygame.font.SysFont("consolas", 64, bold=True)
clock = pygame.time.Clock()
arena_surface = pygame.Surface((ARENA_W, HEIGHT))
band = pygame.Surface((ARENA_W, 110), pygame.SRCALPHA)
band.fill((0, 0, 0, 185))
dim = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
dim.fill((0, 0, 0, 170))

BUTTON_RECTS = {letter: pygame.Rect(ARENA_W + 20, 130 + i * 100, PANEL_W - 40, 88)
                for i, letter in enumerate(LETTERS)}

rig = build_rig(timestep=2e-4, control_every=10, camera_res=(HEIGHT, ARENA_W))
turn_sign = calibrate_turn_sign(rig)
rng = np.random.default_rng()


def sim_time() -> float:
    return rig.sim.mj_data.time


def wrap(text: str, f: pygame.font.Font, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if f.size(trial)[0] <= width or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    return lines + ([line] if line else [])


def colour255(letter: str):
    return tuple(int(c * 255) for c in COLOURS[letter])


# ---- game state ----
questions, qi = [], 0
phase = "ask"                    # "ask" -> "reveal" -> ... -> "over"
fly_letter, fly_locked, on_pad_for, walk_start = "A", False, 0.0, 0.0
fly = None
fly_mode, wander_until, walk_total, halfway_checked = "wander", 0.0, 1.0, False
player_letter = None
score = {"you": 0, "fly": 0}
reveal_start = 0.0
sim_zero = wall_zero = 0.0


def start_question() -> None:
    global phase, fly_letter, fly_locked, on_pad_for, walk_start, player_letter, sim_zero, wall_zero
    global fly, fly_mode, wander_until, halfway_checked
    reset(rig)
    place_answer_pads(rig.sim)
    fly_letter = str(rng.choice(LETTERS))
    fly_locked, on_pad_for, player_letter = False, 0.0, None
    phase, walk_start = "ask", sim_time()
    # First the fly wanders about near its start for a few seconds, then heads for an answer.
    fly = FlyBehaviour(rig, turn_sign, rng, wander_x=(3.0, 13.0), wander_y=(-10.0, 10.0),
                       pause_range=(0.4, 1.2), first_pause=(0.2, 0.8),
                       dash_seconds=0.3, leg_length=(6.0, 8.0))      # stand still, twitch for 0.3 s, repeat
    fly_mode, halfway_checked = "wander", False
    wander_until = sim_time() + float(rng.uniform(*WANDER_S))
    sim_zero, wall_zero = sim_time(), time.perf_counter()


def new_game() -> None:
    global questions, qi, score
    questions = [all_questions[i] for i in rng.permutation(TOTAL)]
    qi, score = 0, {"you": 0, "fly": 0}
    start_question()


def advance() -> None:
    global qi, phase
    qi += 1
    if qi >= TOTAL:
        phase = "over"
    else:
        start_question()


new_game()
frame, running = None, True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            running = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
            if phase == "reveal":
                advance()
            elif phase == "over":
                new_game()
        elif (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
              and phase == "ask" and player_letter is None):
            for letter, rect in BUTTON_RECTS.items():
                if rect.collidepoint(event.pos):
                    player_letter = letter

    # Advance the simulation so its clock follows the real clock (scaled).
    target_time = sim_zero + (time.perf_counter() - wall_zero) * TIME_SCALE
    stop_at = min(target_time, sim_time() + MAX_CATCHUP_S)
    while sim_time() < stop_at:
        now = sim_time()
        if phase == "ask" and not fly_locked and fly_mode == "wander":
            step(rig, fly.signal(now))
            if now >= wander_until:
                fly_mode, walk_start, halfway_checked = "walk", now, False
                walk_total = float(np.hypot(*(thorax_xy(rig) - pad_xy(fly_letter))))
        elif phase == "ask" and not fly_locked:
            remaining = float(np.hypot(*(thorax_xy(rig) - pad_xy(fly_letter))))
            if not halfway_checked and remaining < 0.5 * walk_total:
                halfway_checked = True
                if rng.random() < CHANGE_MIND_CHANCE:             # the fly changes its mind
                    fly_letter = str(rng.choice([l for l in LETTERS if l != fly_letter]))
                    on_pad_for = 0.0
            step(rig, steer(rig, pad_xy(fly_letter), turn_sign))
            close = np.hypot(*(thorax_xy(rig) - pad_xy(fly_letter))) < PAD_RADIUS
            on_pad_for = on_pad_for + rig.dt_control if close else 0.0
            if on_pad_for >= DWELL_S or now - walk_start > TIME_LIMIT_S:
                fly_locked = True
        else:
            step(rig, STOP)
        new = grab_frame(rig)
        if new is not None:
            frame = new
    if sim_time() < target_time - 1e-9:
        wall_zero += (target_time - sim_time()) / TIME_SCALE

    # Round logic.
    if phase == "ask" and fly_locked and player_letter is not None:
        correct = questions[qi]["correct"]
        score["you"] += player_letter == correct
        score["fly"] += fly_letter == correct
        phase, reveal_start = "reveal", time.perf_counter()
    elif phase == "reveal" and time.perf_counter() - reveal_start > REVEAL_S:
        advance()

    # ---- draw ----
    if frame is not None:
        pygame.surfarray.blit_array(arena_surface, frame.swapaxes(0, 1))
        screen.blit(arena_surface, (0, 0))

        for letter in LETTERS:                       # letters floating just above each pad
            x, y = pad_xy(letter)
            pos = floor_to_screen(x, y, 2.5, ARENA_W, HEIGHT)
            if pos is not None:
                text = letter_font.render(letter, True, (255, 255, 255))
                outline = letter_font.render(letter, True, (0, 0, 0))
                rect = text.get_rect(center=pos)
                for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                    screen.blit(outline, rect.move(dx, dy))
                screen.blit(text, rect)

        q = questions[min(qi, TOTAL - 1)]
        if phase == "reveal":                        # green ring round the right pad
            x, y = pad_xy(q["correct"])
            ring = [floor_to_screen(x + (PAD_RADIUS + 0.7) * math.cos(a),
                                    y + (PAD_RADIUS + 0.7) * math.sin(a), 0.1, ARENA_W, HEIGHT)
                    for a in np.linspace(0, 2 * math.pi, 40)]
            if all(p is not None for p in ring):
                pygame.draw.lines(screen, (80, 255, 120), True, ring, 6)

        screen.blit(band, (0, 0))                    # the question
        for i, line in enumerate(wrap(q["question"], question_font, ARENA_W - 40)[:3]):
            screen.blit(question_font.render(line, True, (255, 255, 255)), (20, 14 + i * 34))

        if phase == "reveal":                        # result banner
            you_ok, fly_ok = player_letter == q["correct"], fly_letter == q["correct"]
            banner = (f" Answer: {q['correct']}    You: {'CORRECT' if you_ok else 'WRONG'}"
                      f"    Fly: {'CORRECT' if fly_ok else 'WRONG'} ")
            text = font.render(banner, True, (255, 255, 255), (0, 0, 0))
            screen.blit(text, text.get_rect(midbottom=(ARENA_W // 2, HEIGHT - 16)))

        # ---- the panel on the right ----
        screen.fill((25, 25, 30), (ARENA_W, 0, PANEL_W, HEIGHT))
        screen.blit(font.render(f"YOU {score['you']} - {score['fly']} FLY", True, (255, 255, 255)),
                    (ARENA_W + 20, 14))
        screen.blit(small_font.render(f"Question {min(qi + 1, TOTAL)} of {TOTAL}", True, (180, 180, 190)),
                    (ARENA_W + 20, 50))
        status = "Fly: locked in" if fly_locked else ("Fly: wandering..." if fly_mode == "wander" else "Fly: walking...")
        you = "you: locked in" if player_letter else "you: choose!"
        screen.blit(small_font.render(f"{status}   {you}", True, (180, 180, 190)), (ARENA_W + 20, 82))

        mouse = pygame.mouse.get_pos()
        for letter, rect in BUTTON_RECTS.items():
            fill = (45, 45, 58)
            if phase in ("reveal", "over"):
                if letter == q["correct"]:
                    fill = (30, 110, 50)
                elif letter == player_letter:
                    fill = (120, 35, 35)
            elif rect.collidepoint(mouse) and player_letter is None:
                fill = (65, 65, 85)
            pygame.draw.rect(screen, fill, rect, border_radius=12)
            if letter == player_letter:
                pygame.draw.rect(screen, (255, 220, 60), rect, width=4, border_radius=12)
            pygame.draw.circle(screen, colour255(letter), (rect.x + 38, rect.centery), 26)
            chip = font.render(letter, True, (20, 20, 20))
            screen.blit(chip, chip.get_rect(center=(rect.x + 38, rect.centery)))
            lines = wrap(q["answers"][LETTERS.index(letter)], small_font, rect.width - 150)[:3]
            top = rect.centery - 11 * len(lines)
            for i, line in enumerate(lines):
                screen.blit(small_font.render(line, True, (255, 255, 255)), (rect.x + 80, top + i * 22))
            if phase in ("reveal", "over"):
                tags = [t for t, who in (("YOU", player_letter), ("FLY", fly_letter)) if who == letter]
                for i, tag in enumerate(tags):
                    screen.blit(small_font.render(tag, True, (255, 220, 60)),
                                (rect.right - 52, rect.y + 6 + i * 20))

        if phase == "reveal":
            hint = small_font.render("Space = next question", True, (180, 180, 190))
            screen.blit(hint, hint.get_rect(midbottom=(ARENA_W // 2, HEIGHT - 52)))

        if phase == "over":
            screen.blit(dim, (0, 0))
            if score["you"] > score["fly"]:
                verdict = "YOU WIN!"
            elif score["you"] < score["fly"]:
                verdict = "THE FLY WINS!"
            else:
                verdict = "IT'S A DRAW"
            for string, f, y in [(verdict, big_font, HEIGHT // 2 - 70),
                                 (f"You {score['you']}  -  {score['fly']} Fly", big_font, HEIGHT // 2 + 10),
                                 ("Space = play again    Esc = quit", font, HEIGHT // 2 + 90)]:
                surface = f.render(string, True, (255, 255, 255))
                screen.blit(surface, surface.get_rect(center=(WIDTH // 2, y)))
        pygame.display.flip()
    clock.tick(120)

pygame.quit()
