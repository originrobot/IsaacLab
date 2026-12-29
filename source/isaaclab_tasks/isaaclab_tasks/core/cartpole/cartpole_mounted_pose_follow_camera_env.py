# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Mounted pose-follow Cartpole camera env (phase 2 multi-output fixture).

``CartpoleCameraEnv`` rejects ``len(data_types) != 1`` because its policy
observation stack reads a single image kind. The mounted pose-follow fixture
still uses ``rgb`` for that policy stack, but phase 2 also requests depth /
segmentation / normals on the same official Camera so Host can prove
``sensor.data.output[kind].torch`` via ``O3DERenderer.read_output``.

This subclass only relaxes the single-kind observation guard for the mounted
fixture. It does not alter world side-view ``Isaac-Cartpole-Camera-Direct`` /
``CartpoleCameraEnv``, and it does not invent a parallel render path.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.sensors import save_images_to_file
from isaaclab.utils.images import CameraFrameStack, normalize_camera_image

from .cartpole_direct_env import CartpoleEnv

if TYPE_CHECKING:
    from .cartpole_mounted_pose_follow_cfg import CartpoleMountedPoseFollowEnvCfg


class CartpoleMountedPoseFollowCameraEnv(CartpoleEnv):
    """Direct Cartpole env for the pole-mounted pose-follow multi-output fixture."""

    cfg: CartpoleMountedPoseFollowEnvCfg

    def __init__(self, cfg: CartpoleMountedPoseFollowEnvCfg, render_mode: str | None = None, **kwargs):
        cfg.frame_stack = max(1, cfg.frame_stack)
        if isinstance(cfg.observation_space, list):
            cfg.observation_space = [
                int(cfg.observation_space[0]) * cfg.frame_stack,
                int(cfg.scene.tiled_camera.height),
                int(cfg.scene.tiled_camera.width),
            ]

        data_types = list(cfg.scene.tiled_camera.data_types)
        if "rgb" not in data_types:
            raise ValueError(
                "mounted pose-follow fixture requires 'rgb' in data_types for policy observations; "
                f"got {data_types}"
            )

        super().__init__(cfg, render_mode, **kwargs)

        self._tiled_camera = self.scene["tiled_camera"]
        self._frames = CameraFrameStack(self.num_envs, self.device, self.cfg.frame_stack, channel_first=True)

    def _get_observations(self) -> dict:
        # Policy stack stays on rgb; extra kinds are available on sensor.data.output.
        images = self._tiled_camera.data.output["rgb"].torch
        obs = self._frames(images, functools.partial(normalize_camera_image, data_type="rgb"))

        if self.cfg.write_image_to_file:
            save_images_to_file(self._tiled_camera.data.output["rgb"].torch / 255.0, "cartpole_rgb.png")

        critic_obs = super()._get_observations()["policy"]
        return {"policy": obs, "critic": critic_obs}

    def _reset_idx(self, env_ids: Sequence[int] | None):
        super()._reset_idx(env_ids)
        self._frames.reset(env_ids)
