# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""G1 dual mounted-camera fixture for mounted-camera phase 3.

Same G1 (``G1_MINIMAL_CFG``) carries two official Cameras: one under
``torso_link``, one under ``head_link``. Both open
``update_latest_camera_pose=True`` and resolve ``renderer_cfg`` to
``O3DERendererCfg`` so Host can prove the two RGB streams do not cross-write.

This is a **multi-mount isolation fixture**, not a product locomotion claim.
It does not alter world side-view Cartpole, phase-1 pole mount, or phase-2
multi-kind outputs. Default ``num_envs`` remains 1 (phase-3 / PTC-79 regression).
PTC-80 may open ``num_envs>1`` on this same task; do not force 1 in
``__post_init__``.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass, replace
from isaaclab.visualizers import VisualizerCfg
from isaaclab_assets import G1_MINIMAL_CFG
from isaaclab_o3de.renderers import O3DERendererCfg

from .flat_env_cfg import G1FlatEnvCfg
from .rough_env_cfg import G1SceneCfg


# Explicit fixture name used in evidence / reports.
DUAL_MOUNTED_FIXTURE_NAME = "g1_torso_head_dual_mounted_rgb"
DUAL_MOUNTED_FIXTURE_NOTE = (
    "多挂载夹具：同一台 G1 上躯干 torso_link 与头部 head_link 各挂一台彩色相机，"
    "update_latest_camera_pose=True，renderer=o3de；用于证明两路帧不串写。"
    "不是产品速度任务验收。默认 num_envs=1；PTC-80 可在同一任务上开 num_envs>1。"
)

# Shared product renderer cfg so both cameras equal-share one O3DERenderer / Native Host.
_PHASE3_SHARED_O3DE_RENDERER = O3DERendererCfg()

# Chest-mounted offset from official G1 depth student (world convention).
TORSO_OFFSET_POS = (0.0576, 0.0175, 0.4299)
TORSO_OFFSET_ROT = (0.9150, 0.0, -0.4035, 0.0)

# Head PoV offset from contrib g1_robot_pov_camera_cfg (ROS convention).
HEAD_OFFSET_POS = (0.04485, 0.0, 0.35325)
HEAD_OFFSET_ROT = (-0.62721, 0.62721, -0.32651, 0.32651)


@configclass
class G1TorsoMountedRgbCameraCfg(CameraCfg):
    """Official Camera mounted on G1 torso_link (phase-3 dual fixture)."""

    prim_path: str = "{ENV_REGEX_NS}/Robot/torso_link/TorsoCam"
    update_latest_camera_pose: bool = True
    offset: CameraCfg.OffsetCfg = CameraCfg.OffsetCfg(
        pos=TORSO_OFFSET_POS,
        rot=TORSO_OFFSET_ROT,
        convention="world",
    )
    data_types: list[str] = ["rgb"]
    spawn: sim_utils.PinholeCameraCfg = sim_utils.PinholeCameraCfg(
        focal_length=24.0,
        focus_distance=400.0,
        horizontal_aperture=20.955,
        clipping_range=(0.05, 20.0),
    )
    width: int = 96
    height: int = 96
    renderer_cfg: O3DERendererCfg = _PHASE3_SHARED_O3DE_RENDERER


@configclass
class G1HeadMountedRgbCameraCfg(CameraCfg):
    """Official Camera mounted on G1 head_link (phase-3 dual fixture)."""

    prim_path: str = "{ENV_REGEX_NS}/Robot/torso_link/head_link/HeadCam"
    update_latest_camera_pose: bool = True
    offset: CameraCfg.OffsetCfg = CameraCfg.OffsetCfg(
        pos=HEAD_OFFSET_POS,
        rot=HEAD_OFFSET_ROT,
        convention="ros",
    )
    data_types: list[str] = ["rgb"]
    spawn: sim_utils.PinholeCameraCfg = sim_utils.PinholeCameraCfg(
        focal_length=15.0,
        focus_distance=400.0,
        horizontal_aperture=20.955,
        clipping_range=(0.1, 5.0),
    )
    width: int = 96
    height: int = 96
    renderer_cfg: O3DERendererCfg = _PHASE3_SHARED_O3DE_RENDERER


@configclass
class G1DualMountedCameraSceneCfg(G1SceneCfg):
    """Flat-terrain G1 scene with torso + head mounted RGB cameras only."""

    # Phase-3 fixture keeps height scanner off (flat path); dual RGB only.
    height_scanner = None
    torso_camera: G1TorsoMountedRgbCameraCfg = G1TorsoMountedRgbCameraCfg()
    head_camera: G1HeadMountedRgbCameraCfg = G1HeadMountedRgbCameraCfg()


@configclass
class G1DualMountedCameraEnvCfg(G1FlatEnvCfg):
    """Manager-based G1 velocity env whose cameras are the dual-mount RGB fixture.

    Policy observations stay proprioceptive (flat G1). Host proofs read
    ``scene['torso_camera'].data.output['rgb'].torch`` and
    ``scene['head_camera'].data.output['rgb'].torch`` via official
    ``O3DERenderer.read_output``.
    """

    scene: G1DualMountedCameraSceneCfg = G1DualMountedCameraSceneCfg(num_envs=1, env_spacing=2.5)

    def __post_init__(self):
        super().__post_init__()
        # Flat G1 already sets G1_MINIMAL_CFG + plane terrain. Reinforce fixture bounds.
        # Default scene.num_envs stays 1 from the field; do not force 1 here so PTC-80
        # can open num_envs>1 via CLI / resolve_task_config without a second gym id.
        self.scene.robot = replace(G1_MINIMAL_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        # Keep both cameras on the identical O3DERendererCfg instance (shared Host).
        self.scene.torso_camera.renderer_cfg = _PHASE3_SHARED_O3DE_RENDERER
        self.scene.head_camera.renderer_cfg = _PHASE3_SHARED_O3DE_RENDERER
        self.sim.visualizer_cfgs = VisualizerCfg(eye=(2.0, 2.0, 1.5))
