"""Stage 2.3: run many rounds without drawing and check the fly reliably reaches its pad."""
import numpy as np

from fly_rps.arena import PAD_RADIUS, place_pads, random_layout
from fly_rps.fly_sim import build_rig, reset, step, thorax_xy
from fly_rps.pilot import calibrate_turn_sign, steer

ROUNDS = 30
DWELL_S = 0.5
TIME_LIMIT_S = 10.0

rig = build_rig(timestep=2e-4, control_every=10)
turn_sign = calibrate_turn_sign(rig)
rng = np.random.default_rng(123)

times, failures = [], 0
for i in range(ROUNDS):
    reset(rig)
    layout = random_layout(rng)
    place_pads(rig.sim, layout)
    choice = str(rng.choice(list(layout)))
    target = layout[choice]

    t, on_pad_for = 0.0, 0.0
    while t < TIME_LIMIT_S and on_pad_for < DWELL_S:
        step(rig, steer(rig, target, turn_sign))
        t += rig.dt_control
        close = np.hypot(*(thorax_xy(rig) - target)) < PAD_RADIUS
        on_pad_for = on_pad_for + rig.dt_control if close else 0.0

    ok = on_pad_for >= DWELL_S
    failures += not ok
    if ok:
        times.append(t - DWELL_S)
    print(f"round {i + 1:2d}: {choice:9s} {'reached in %.2f s' % (t - DWELL_S) if ok else 'FAILED'}")

print(f"\n{ROUNDS - failures}/{ROUNDS} reached their pad")
if times:
    print(f"arrival time: mean {np.mean(times):.2f} s, slowest {np.max(times):.2f} s")