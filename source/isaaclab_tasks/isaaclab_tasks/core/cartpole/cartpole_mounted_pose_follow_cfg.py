# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Cartpole pose-follow camera fixture for mounted-camera phase 1.

This is a **pose-follow fixture**, not an arm or humanoid product task. It mounts
the official Camera under the moving Cartpole ``pole`` link, turns on
``update_latest_camera_pose``, and resolves ``renderer_cfg`` to ``O3DERendererCfg``
so phase 1 can prove: world pose refresh → ``O3DERenderer.update_camera`` → rgb
that changes when the parent link moves.

It does **not** replace or alter the existing world side-view Cartpole camera
(``CartpoleTiledCameraCfg`` / ``Isaac-Cartpole-Camera-Direct``).
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_o3de.renderers import O3DERendererCfg

from .cartpole_direct_env_cfg import CartpoleEnvCfg, CartpoleSceneCfg


# Explicit fixture name used in evidence / reports.
MOUNTED_POSE_FOLLOW_FIXTURE_NAME = "cartpole_pole_mounted_pose_follow"
MOUNTED_POSE_FOLLOW_NOTE = (
    "位姿跟随夹具：相机挂在 Cartpole 运动杆 (pole) 上，用于证明挂载位姿刷新与 "
    "renderer=o3de 出 rgb；不是手臂或人形产品任务。"
)


@configclass
class CartpoleMountedPoseFollowCameraCfg(CameraCfg):
    """Official Camera mounted on the Cartpole pole link (pose-follow fixture)."""

    prim_path: str = "{ENV_REGEX_NS}/Robot/pole/Camera"
    update_latest_camera_pose: bool = True
    offset: CameraCfg.OffsetCfg = CameraCfg.OffsetCfg(
        # Mid-to-tip of the pole in the link frame; identity world-convention offset so the
        # camera's world orientation tracks the pole as cart_to_pole rotates.
        pos=(0.0, 0.0, 0.35),
        rot=(0.0, 0.0, 0.0, 1.0),
        convention="world",
    )
    data_types: list[str] = ["rgb"]
    spawn: sim_utils.PinholeCameraCfg = sim_utils.PinholeCameraCfg(
        focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.05, 20.0)
    )
    width: int = 96
    height: int = 96
    # Already resolved — this fixture is o3de-only. Product default transport stays on O3DERendererCfg.
    renderer_cfg: O3DERendererCfg = O3DERendererCfg()


@configclass
class CartpoleMountedPoseFollowSceneCfg(CartpoleSceneCfg):
    """Cartpole scene with the pole-mounted pose-follow camera (no ground plane)."""

    ground = None
    tiled_camera: CartpoleMountedPoseFollowCameraCfg = CartpoleMountedPoseFollowCameraCfg()


@configclass
class CartpoleMountedPoseFollowEnvCfg(CartpoleEnvCfg):
    """Direct Cartpole env whose only camera is the pole-mounted pose-follow fixture.

    Reuses :class:`CartpoleCameraEnv` (reads ``sensor.data.output["rgb"].torch``).
    """

    write_image_to_file = False
    frame_stack: int = 2
    observation_space = [3, 96, 96]
    state_space = 4
    scene: CartpoleMountedPoseFollowSceneCfg = CartpoleMountedPoseFollowSceneCfg(num_envs=1, env_spacing=20.0)
    # Wider pole angle so motion is visible in the mounted view.
    initial_pole_angle_range = (-0.35 * math.pi, 0.35 * math.pi)

    def __post_init__(self):
        super().__post_init__()
        self.sim.visualizer_cfgs = VisualizerCfg(eye=(20.0, 20.0, 20.0))
