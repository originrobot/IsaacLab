# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""End-to-end integration: a real Newton simulation drives the O3DE bridge visualizer.

Prerequisites (this test does NOT start them itself):

- The O3DE project launcher is already running (from ``D:\\GitRepo\\IsaacLabO3DEProject``, with
  ``--regset=/Amazon/AzCore/Streamer/UseAllHardware=true --regset=/Amazon/AzCore/Bootstrap/wait_for_connect=0``;
  see that project's README). The bridge listener occupies 127.0.0.1:7432.
- The first run fetches the Franka USD from the NVIDIA asset cloud (Nucleus), so network access
  is required until the asset is cached.

The scene mirrors the shipped ``franka_table`` mapping: a Franka arm (11 links), two dynamic
cubes, and a static table. Poses stream to the O3DE viewport over the shared-memory state
channel; the assertions stay Python-side (bridge alive, no disconnect, sim time advances,
reset path survives) while visual correctness is judged in the O3DE window.
"""

import argparse

import pytest
import torch
from isaaclab_physx.app.kit_launcher import KitLauncher

from isaaclab.app import AppLauncher

# AppLauncher always starts Kit and exits the process (SystemExit) when Isaac Sim is not
# installed, which would abort pytest collection of the whole suite. Skip the module instead.
if not KitLauncher.is_available():
    pytest.skip("requires an Isaac Sim / Kit installation (AppLauncher starts Kit)", allow_module_level=True)

parser = argparse.ArgumentParser(description="O3DE bridge visualizer integration test.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args([])
app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

from isaaclab_o3de.visualizers import O3DEBackendCfg, O3DEVisualizer

from isaaclab.visualizers import VisualizerCfg

from isaaclab.assets import RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, SimulationContext, schemas
from isaaclab.sim.spawners import shapes
from isaaclab.utils import configclass

from isaaclab_assets import FRANKA_PANDA_CFG

pytestmark = [pytest.mark.integration, pytest.mark.rendering]

NUM_STEPS = 200
RESET_AT = 120


@configclass
class BridgeSceneCfg(InteractiveSceneCfg):
    """Franka plus two dynamic cubes, named to match the shipped mapping's suffixes."""

    robot = FRANKA_PANDA_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    cube_a = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/cube_a",
        spawn=shapes.CuboidCfg(
            size=(0.08, 0.08, 0.08),
            rigid_props=schemas.RigidBodyBaseCfg(),
            collision_props=schemas.CollisionBaseCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.4, 0.2, 0.1)),
    )
    cube_b = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/cube_b",
        spawn=shapes.CuboidCfg(
            size=(0.06, 0.06, 0.06),
            rigid_props=schemas.RigidBodyBaseCfg(),
            collision_props=schemas.CollisionBaseCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, -0.2, 0.1)),
    )


def test_franka_scene_drives_o3de_visualizer():
    """A real Franka simulation streams poses through the bridge for 200 physics steps."""
    sim_cfg = SimulationCfg(dt=1.0 / 120.0, visualizer_cfgs=[VisualizerCfg(backend=O3DEBackendCfg())])
    sim = SimulationContext(sim_cfg)
    scene = InteractiveScene(BridgeSceneCfg(num_envs=1, env_spacing=2.0))
    robot = scene["robot"]

    sim.reset()
    visualizers = [viz for viz in sim.visualizers if isinstance(viz, O3DEVisualizer)]
    assert len(visualizers) == 1, f"Expected exactly one O3DE visualizer, found {len(visualizers)}"
    viz = visualizers[0]
    assert viz.is_running(), "The bridge must connect to the running O3DE launcher."

    sim_dt = sim.get_physics_dt()
    base_targets = robot.data.default_joint_pos.clone()

    try:
        for step in range(NUM_STEPS):
            if step == RESET_AT:
                sim.reset()
                assert viz.is_running(), "The bridge must survive a simulation reset."

            phase = 2.0 * torch.pi * 0.25 * sim.get_physics_step_count() * sim_dt
            offsets = 0.1 * torch.sin(phase + 0.5 * torch.arange(base_targets.shape[-1], device=base_targets.device))
            robot.set_joint_position_target(base_targets + offsets)
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim_dt)

            if step % 40 == 0:
                assert viz.is_running(), f"Bridge died at step {step}."

        assert viz.is_running(), "The bridge must stay alive for the whole run."
        assert viz._sim_time > 0.0, "Visualizer sim time must advance."  # noqa: SLF001 - black-box only via time
    finally:
        sim.stop()
        SimulationContext.clear_instance()

    assert not viz.is_running(), "Teardown must close the bridge session."


if __name__ == "__main__":
    simulation_app.launch()
    try:
        test_franka_scene_drives_o3de_visualizer()
        print("[ok] integration test passed")
    finally:
        simulation_app.close()
