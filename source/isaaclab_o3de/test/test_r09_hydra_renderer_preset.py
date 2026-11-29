# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""R09 Hydra renderer=o3de preset resolution tests.

Mirrors the existing visualizer CLI preset tests: setup_preset_cli + resolve_task_config
only. These tests must not launch Kit, Game, NativeHost, or a simulator.
"""

from __future__ import annotations

import argparse

import pytest
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_o3de.renderers import O3DERendererCfg
from isaaclab_tasks.core.cartpole.cartpole_direct_camera_env_cfg import (
    CartpoleCameraEnvCfg as CartpoleDirectCameraEnvCfg,
)
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli
from isaaclab_tasks.utils.hydra import resolve_presets

from isaaclab.app import add_launcher_args
from isaaclab.utils import validate

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

TASK = "Isaac-Cartpole-Camera-Direct"

RGB_ARGV = [
    "--task",
    TASK,
    "--num_envs",
    "1",
    "physics=newton_mjwarp",
    "renderer=o3de",
    "presets=rgb",
]


def _parse_like_simple_agent(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--disable_fabric", action="store_true", default=False)
    parser.add_argument("--num_envs", type=int, default=None)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    add_launcher_args(parser)
    parser.set_defaults(device=None)
    return setup_preset_cli(parser, argv)


def _tiled_camera(env_cfg):
    return env_cfg.scene.tiled_camera


def test_setup_preset_cli_canonicalizes_renderer_o3de_argv():
    args, overrides = _parse_like_simple_agent(RGB_ARGV)
    assert args.task == TASK
    assert args.num_envs == 1
    assert "renderer=o3de" in overrides
    assert "physics=newton_mjwarp" in overrides
    assert "presets=rgb" in overrides


def test_resolve_task_config_selects_o3de_renderer_for_rgb():
    args, overrides = _parse_like_simple_agent(RGB_ARGV)
    env_cfg, _agent_cfg = resolve_task_config(args.task, "", overrides=overrides)
    camera = _tiled_camera(env_cfg)
    assert isinstance(camera.renderer_cfg, O3DERendererCfg)
    assert camera.renderer_cfg.renderer_type == "o3de"
    assert camera.renderer_cfg.launcher_type is None
    assert camera.renderer_cfg.frame_transport == "cpu_readback"
    assert camera.data_types == ["rgb"]
    validate(env_cfg)


def test_resolve_presets_albedo_with_o3de_fails_closed_and_keeps_albedo():
    cfg = resolve_presets(CartpoleDirectCameraEnvCfg(), {"o3de", "albedo"})
    camera = _tiled_camera(cfg)
    assert isinstance(camera.renderer_cfg, O3DERendererCfg)
    assert camera.data_types == ["albedo"]
    with pytest.raises(ValueError, match=r"Renderer O3DERendererCfg only supports data types"):
        validate(cfg)
    assert camera.data_types == ["albedo"]


def test_resolve_presets_depth_with_o3de_validates_and_keeps_depth():
    cfg = resolve_presets(CartpoleDirectCameraEnvCfg(), {"o3de", "depth"})
    camera = _tiled_camera(cfg)
    assert isinstance(camera.renderer_cfg, O3DERendererCfg)
    assert camera.data_types == ["depth"]
    assert cfg.observation_space == [1, 96, 96]
    assert cfg.write_image_to_file is False
    validate(cfg)


@pytest.mark.parametrize(
    "unsupported_preset",
    ["albedo", "simple_shading_full_mdl"],
)
def test_resolve_presets_unsupported_kind_with_o3de_fails_closed(unsupported_preset):
    cfg = resolve_presets(CartpoleDirectCameraEnvCfg(), {"o3de", unsupported_preset})
    camera = _tiled_camera(cfg)
    assert isinstance(camera.renderer_cfg, O3DERendererCfg)
    assert unsupported_preset in camera.data_types or camera.data_types == [unsupported_preset]
    with pytest.raises(ValueError, match="only supports data types"):
        validate(cfg)
    assert camera.data_types == [unsupported_preset] or unsupported_preset in camera.data_types


def test_resolve_presets_semantic_segmentation_with_o3de_validates():
    cfg = resolve_presets(CartpoleDirectCameraEnvCfg(), {"o3de", "semantic_segmentation"})
    camera = _tiled_camera(cfg)
    assert isinstance(camera.renderer_cfg, O3DERendererCfg)
    assert camera.data_types == ["semantic_segmentation"]
    validate(cfg)


def test_default_path_without_renderer_o3de_stays_on_newton():
    args, overrides = _parse_like_simple_agent(
        ["--task", TASK, "--num_envs", "1", "physics=newton_mjwarp", "presets=rgb"]
    )
    assert "renderer=o3de" not in overrides
    env_cfg, _agent_cfg = resolve_task_config(args.task, "", overrides=overrides)
    camera = _tiled_camera(env_cfg)
    assert not isinstance(camera.renderer_cfg, O3DERendererCfg)
    assert isinstance(camera.renderer_cfg, NewtonWarpRendererCfg)
    assert camera.data_types == ["rgb"]
    validate(env_cfg)


def test_official_newton_rgb_direct_preset_still_validates():
    cfg = resolve_presets(CartpoleDirectCameraEnvCfg(), {"newton_renderer", "rgb"})
    camera = _tiled_camera(cfg)
    assert isinstance(camera.renderer_cfg, NewtonWarpRendererCfg)
    assert not isinstance(camera.renderer_cfg, O3DERendererCfg)
    validate(cfg)
