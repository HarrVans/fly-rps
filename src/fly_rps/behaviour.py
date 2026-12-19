"""What the fly's body does: wander, run away, or freeze. Produces the drive signal each step."""
from __future__ import annotations

import math

import numpy as np

from fly_rps.fly_sim import FlyRig, thorax_xy
from fly_rps.pilot import steer, wrap, yaw

STOP = np.array([0.0, 0.0])          # zero drive = stand still
WANDER_X = (4.0, 22.0)               # mm; wander targets stay inside this box
WANDER_Y = (-10.0, 10.0)
LIMIT_X = (2.0, 24.0)                # mm; escape targets are kept inside this box
LIMIT_Y = (-11.0, 11.0)
SAFE_X = (1.0, 25.0)                 # mm; if the fly gets outside this box it turns back in
SAFE_Y = (-12.0, 12.0)               # (the camera sees about x -4 to 31 and y +/-15 at the edges)
RETURN_MARGIN = 3.0                  # mm; it heads for a point this far inside the box
ARRIVE_DIST = 1.5                    # mm; close enough to a target
LEG_LENGTH = (2.0, 6.0)              # mm; how far each quick dash goes
LEG_DRIVE = (0.9, 1.05)              # forward drive per dash (0.8 is the usual walking speed)
LEG_ANGLE = 1.2                      # radians; a dash heads within this of where the fly is facing
RETARGET_EVERY = (5.0, 10.0)         # seconds; effectively never, dashes are short
PAUSE_RANGE = (1.5, 5.0)             # seconds standing still between dashes
PAUSE_CHANCE = 1.0                   # chance of pausing after a dash (1.0 = always)
FIRST_PAUSE = (1.0, 3.0)             # seconds the fly stays still at the very start
AFTER_ESCAPE_PAUSE = 0.8             # seconds frozen after running away
ESCAPE_DISTANCE = 16.0               # mm
ESCAPE_MAX_S = 1.2
ESCAPE_BASE, ESCAPE_TURN = 1.0, 0.2  # faster walking than normal
MAX_UTURN = math.radians(80)         # escape direction may be at most this far from "directly away"
ZIGZAG_EVERY = (0.2, 0.35)           # seconds between direction changes while escaping
ZIGZAG_ANGLE = math.radians(50)


class FlyBehaviour:
    def __init__(self, rig: FlyRig, turn_sign: float, rng: np.random.Generator,
                 wander_x=WANDER_X, wander_y=WANDER_Y, pause_range=PAUSE_RANGE,
                 first_pause=FIRST_PAUSE, dash_seconds=None, leg_length=LEG_LENGTH):
        self.rig, self.turn_sign, self.rng = rig, turn_sign, rng
        self.wander_x, self.wander_y, self.pause_range = wander_x, wander_y, pause_range
        self.dash_seconds, self.leg_length = dash_seconds, leg_length      # dash_seconds: stop each dash after this long
        self.leg_start = 0.0
        self.state = "pause"
        self.until = float(rng.uniform(*first_pause))
        self.waypoint = np.zeros(2)
        self.leg_drive = 0.8
        self.retarget_at = 0.0
        self.escape_direction = 0.0
        self.next_zigzag = 0.0

    # ---- things the game can tell the fly to do ----
    def start_escape(self, away: float, now: float) -> None:
        """Run, roughly away from the threat. 'away' is the direction directly away from it.

        The fly can't turn on the spot, so the direction is pulled toward where its nose is
        already pointing (never more than MAX_UTURN from 'away').
        """
        offset = wrap(yaw(self.rig) - away)
        self.escape_direction = away + float(np.clip(offset, -MAX_UTURN, MAX_UTURN))
        self._aim_escape(self.escape_direction)
        self.state, self.until = "escape", now + ESCAPE_MAX_S
        self.next_zigzag = now + self.rng.uniform(*ZIGZAG_EVERY)

    def stun(self, now: float, seconds: float) -> None:
        self.state, self.until = "stunned", now + seconds

    # ---- internals ----
    def _aim_escape(self, direction: float) -> None:
        goal = thorax_xy(self.rig) + ESCAPE_DISTANCE * np.array([math.cos(direction), math.sin(direction)])
        self.waypoint = np.array([np.clip(goal[0], *LIMIT_X), np.clip(goal[1], *LIMIT_Y)])

    def _distance_to_waypoint(self) -> float:
        return float(np.hypot(*(thorax_xy(self.rig) - self.waypoint)))

    def _pick_leg(self, now: float) -> None:
        angle = yaw(self.rig) + self.rng.uniform(-LEG_ANGLE, LEG_ANGLE)     # mostly straight ahead
        goal = thorax_xy(self.rig) + self.rng.uniform(*self.leg_length) * np.array([math.cos(angle), math.sin(angle)])
        self.waypoint = np.array([np.clip(goal[0], *self.wander_x), np.clip(goal[1], *self.wander_y)])
        self.leg_drive = self.rng.uniform(*LEG_DRIVE)
        self.leg_start = now
        self.retarget_at = now + self.rng.uniform(*RETARGET_EVERY)

    def _wander_signal(self) -> np.ndarray:
        turn = min(0.4, self.leg_drive - 0.4, 1.2 - self.leg_drive)
        return steer(self.rig, self.waypoint, self.turn_sign, self.leg_drive, turn)

    def signal(self, now: float) -> np.ndarray:
        """Drive signal [left, right] for the next control step."""
        pos = thorax_xy(self.rig)
        outside = not (SAFE_X[0] <= pos[0] <= SAFE_X[1] and SAFE_Y[0] <= pos[1] <= SAFE_Y[1])
        if outside and self.state in ("wander", "escape"):
            self.state = "return"                  # too near the edge of the screen: come back in
        if self.state == "return":
            m = RETURN_MARGIN
            inside_enough = (SAFE_X[0] + m / 2 <= pos[0] <= SAFE_X[1] - m / 2
                             and SAFE_Y[0] + m / 2 <= pos[1] <= SAFE_Y[1] - m / 2)
            if inside_enough:
                self.state, self.until = "pause", now
            else:
                self.waypoint = np.array([np.clip(pos[0], SAFE_X[0] + m, SAFE_X[1] - m),
                                          np.clip(pos[1], SAFE_Y[0] + m, SAFE_Y[1] - m)])
                return steer(self.rig, self.waypoint, self.turn_sign)
        if self.state == "pause" and now >= self.until:
            self._pick_leg(now)
            self.state = "wander"
        if self.state == "wander":
            timed_out = self.dash_seconds is not None and now - self.leg_start >= self.dash_seconds
            if timed_out or self._distance_to_waypoint() < ARRIVE_DIST:
                self.state = "pause"
                pause = self.rng.uniform(*self.pause_range) if self.rng.random() < PAUSE_CHANCE else 0.0
                self.until = now + pause
            elif now >= self.retarget_at:
                self._pick_leg(now)                # changed its mind
                return self._wander_signal()
            else:
                return self._wander_signal()
        elif self.state == "escape":
            if now >= self.until or self._distance_to_waypoint() < ARRIVE_DIST:
                self.state, self.until = "pause", now + AFTER_ESCAPE_PAUSE
            else:
                if now >= self.next_zigzag:
                    self._aim_escape(self.escape_direction + self.rng.uniform(-ZIGZAG_ANGLE, ZIGZAG_ANGLE))
                    self.next_zigzag = now + self.rng.uniform(*ZIGZAG_EVERY)
                return steer(self.rig, self.waypoint, self.turn_sign, ESCAPE_BASE, ESCAPE_TURN)
        elif self.state == "stunned" and now >= self.until:
            self.state, self.until = "pause", now
        return STOP
