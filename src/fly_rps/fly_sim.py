"""One simulated fly on flat ground, driven by FlyGym's hybrid turning controller."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from flygym import Simulation
from flygym.anatomy import BodySegment, ContactBodiesPreset
from flygym.compose import FlatGroundWorld
from flygym.utils.math import Rotation3D

from fly_rps.arena import add_pads
from fly_rps.swat import add_swatter
from fly_rps.trivia import add_answer_pads
from flygym_demo.complex_terrain import (
    HybridControllerObservation,
    HybridTurningController,
    LocomotionAction,
    PreprogrammedSteps,
    apply_locomotion_action,
    make_locomotion_fly,
)


ARENA_CAMERA = "arena"
CAMERA_POS = (-16.5, 0.0, 22.5)      # mm; about 45 degrees down onto the arena
CAMERA_TARGET = (6.0, 0.0, 0.0)
CAMERA_FOVY = 45.0


def _look_at_axes(pos, target) -> tuple:
    """MuJoCo 'xyaxes' (camera right and up vectors) for a camera at pos looking at target."""
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    forward = target - pos
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return (*right, *up)


@dataclass
class FlyRig:
    """Everything needed to simulate one fly. Build it once and reuse it across rounds."""

    sim: Simulation
    fly: object
    controller: HybridTurningController
    steps: PreprogrammedSteps
    dof_order: object
    thorax_idx: int
    control_every: int          # physics steps per controller update

    @property
    def dt_control(self) -> float:
        """Seconds of simulated time that one call to step() advances."""
        return self.control_every * self.sim.timestep


def build_rig(
    timestep: float | None = None,
    control_every: int = 1,
    camera_res: tuple[int, int] | None = None,
) -> FlyRig:
    """timestep: physics step in seconds (None = FlyGym default, 0.0001).
    control_every: run the controller once per this many physics steps. The controller's
    output changes slowly, so updating it less often is much cheaper.
    camera_res: (height, width) in pixels. If given, adds a fixed angled camera over the
    arena and a renderer, so grab_frame() works."""
    fly = make_locomotion_fly(name="fly", add_adhesion=True, colorize=True)
    world = FlatGroundWorld()
    add_pads(world)
    add_swatter(world)
    add_answer_pads(world)
    world.add_fly(
        fly,
        [0, 0, 0.8],                           # spawn position in mm (x, y, z)
        Rotation3D("quat", [1, 0, 0, 0]),      # facing +x
        bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,
        add_ground_contact_sensors=False,
    )
    if camera_res is not None:
        world.mjcf_root.worldbody.add_camera(
            name=ARENA_CAMERA,
            pos=CAMERA_POS,
            fovy=CAMERA_FOVY,
            **Rotation3D("xyaxes", _look_at_axes(CAMERA_POS, CAMERA_TARGET)).as_kwargs(),
        )
    sim = Simulation(world, timestep=timestep)
    if camera_res is not None:
        sim.set_renderer(
            ARENA_CAMERA, camera_res=camera_res, playback_speed=1.0, output_fps=30,
            buffer_frames=True,
        )
    steps = PreprogrammedSteps()
    dof_order = fly.get_actuated_jointdofs_order("position")
    controller = HybridTurningController(
        timestep=sim.timestep * control_every,
        preprogrammed_steps=steps,
        output_dof_order=dof_order,
    )
    thorax_idx = fly.get_bodysegs_order().index(BodySegment("c_thorax"))
    return FlyRig(sim, fly, controller, steps, dof_order, thorax_idx, control_every)


def reset(rig: FlyRig) -> None:
    """Put the fly back at the start, standing, ready to walk."""
    rig.sim.reset()
    rig.controller.reset(seed=0)
    apply_locomotion_action(
        rig.sim,
        rig.fly.name,
        LocomotionAction(
            joint_angles=rig.steps.default_pose_by_dof_order(rig.dof_order),
            adhesion_onoff=np.ones(6, dtype=bool),
        ),
    )
    rig.sim.warmup()


def step(rig: FlyRig, signal) -> None:
    """Update the controller once, then advance physics by rig.control_every steps.
    signal = [left, right] descending drive, roughly 0.4 to 1.2 (equal = walk straight)."""
    obs = HybridControllerObservation.from_sim(rig.sim, rig.fly.name)
    action = rig.controller.step(np.asarray(signal, dtype=float), obs)
    apply_locomotion_action(rig.sim, rig.fly.name, action)
    for _ in range(rig.control_every):
        rig.sim.step()


def thorax_xy(rig: FlyRig) -> np.ndarray:
    """Thorax position on the floor, in mm."""
    return rig.sim.get_body_positions(rig.fly.name)[rig.thorax_idx][:2].copy()


def grab_frame(rig: FlyRig):
    """Return the newest rendered frame (height x width x 3 uint8), or None if no frame is
    due yet (frames are produced at 30 per simulated second)."""
    renderer = rig.sim.renderer
    if not renderer.render_as_needed(rig.sim.mj_data):
        return None
    frames = renderer.frames[ARENA_CAMERA]
    frame = frames[-1]
    frames.clear()               # don't let memory grow
    return frame
