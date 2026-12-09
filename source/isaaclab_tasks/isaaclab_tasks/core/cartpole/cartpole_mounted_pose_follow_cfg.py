# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Cartpole pose-follow camera fixture for mounted-camera phases 1–2.

This is a **pose-follow fixture**, not an arm or humanoid product task. It mounts
the official Camera under the moving Cartpole ``pole`` link, turns on
``update_latest_camera_pose``, and resolves ``renderer_cfg`` to ``O3DERendererCfg``
so Host can prove: world pose refresh → ``O3DERenderer.update_camera`` →
``read_output`` into ``sensor.data.output[kind].torch``.

Phase 1 delivered ``rgb`` pose-follow. Phase 2 keeps that path and adds the
already-supported kinds ``depth``, ``semantic_segmentation``,
``instance_segmentation``, and camera-attached ``normals`` (not a material
normal map, not mesh vertex normals). Other supported kinds are not auto-opened
here.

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

# Phase 2 data_types on the mounted fixture (rgb kept for pose-follow + policy obs).
MOUNTED_POSE_FOLLOW_DATA_TYPES: list[str] = [
    "rgb",
    "depth",
    "semantic_segmentation",
    "instance_segmentation",
    "normals",
]


@configclass
class CartpoleMountedPoseFollowCameraCfg(CameraCfg):
    """Official Camera mounted on the Cartpole pole link (pose-follow fixture)."""

    prim_path: str = "{ENV_REGEX_NS}/Robot/pole/Camera"
    update_latest_camera_pose: bool = True
    offset: CameraCfg.OffsetCfg = CameraCfg.OffsetCfg(
        # Mid-to-tip of the pole. World-convention +X forward; RotY(-90°) aims camera +X
        # along pole -Z (toward cart/slider). Identity rot only sees unlabeled O3DE
        # environment → DepthLinear all-miss (+inf) and IdOutput all BACKGROUND 0.
        pos=(0.0, 0.0, 0.35),
        rot=(0.0, -0.7071067811865476, 0.0, 0.7071067811865476),
        convention="world",
    )
    data_types: list[str] = MOUNTED_POSE_FOLLOW_DATA_TYPES
    spawn: sim_utils.PinholeCameraCfg = sim_utils.PinholeCameraCfg(
        focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.05, 20.0)
    )
    width: int = 96
    height: int = 96
    # Already resolved — this fixture is o3de-only. Product default transport stays on O3DERendererCfg.
    renderer_cfg: O3DERendererCfg = O3DERendererCfg(
        # dx12_gpu_copy syncs experimental=True; device staging refuses GPU colorize.
        colorize_semantic_segmentation=False,
        colorize_instance_segmentation=False,
    )


@configclass
class CartpoleMountedPoseFollowSceneCfg(CartpoleSceneCfg):
    """Cartpole scene with the pole-mounted pose-follow camera (no ground plane)."""

    ground = None
    tiled_camera: CartpoleMountedPoseFollowCameraCfg = CartpoleMountedPoseFollowCameraCfg()


@configclass
class CartpoleMountedPoseFollowEnvCfg(CartpoleEnvCfg):
    """Direct Cartpole env whose only camera is the pole-mounted pose-follow fixture.

    Policy observations still read ``sensor.data.output["rgb"].torch`` via the
    mounted multi-output env. Extra kinds are for Host ``read_output`` proofs.
    """

    write_image_to_file = False
    frame_stack: int = 2
    observation_space = [3, 96, 96]
    state_space = 4
    scene: CartpoleMountedPoseFollowSceneCfg = CartpoleMountedPoseFollowSceneCfg(num_envs=1, env_spacing=20.0)
    # Wider pole angle so motion is visible in the mounted view.
    initial_pole_angle_range = (0.9, 1.3)  # keep look-toward-cart FOV on labeled robot meshes under mild swing

    def __post_init__(self):
        super().__post_init__()
        self.sim.visualizer_cfgs = VisualizerCfg(eye=(20.0, 20.0, 20.0))
