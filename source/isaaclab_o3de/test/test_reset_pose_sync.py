# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Kitless: env.reset() must submit visualizer poses even without RTX sensors.

NativeO3DEVisualizer.initialize() publishes the gym.make spawn pose. Capture and
interactive reset then call env.reset(), which writes a new physics pose. If reset
only renders for RTX sensors, the native host keeps the spawn pose.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, ManagerBasedEnv

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def _direct_env(*, visualizers, has_rtx_sensors: bool, num_rerenders: int):
    env = object.__new__(DirectRLEnv)
    env._is_closed = True
    env.cfg = DirectRLEnvCfg(num_rerenders_on_reset=num_rerenders, wait_for_textures=False)
    env.scene = SimpleNamespace(num_envs=1, reset=lambda ids: None, write_data_to_sim=lambda: None)
    renders: list[int] = []
    env.sim = SimpleNamespace(
        device="cpu",
        visualizers=list(visualizers),
        forward=lambda: None,
        render=lambda: renders.append(1),
        render_context=SimpleNamespace(reset_scene_state_cadence=lambda: None),
    )
    env.has_rtx_sensors = has_rtx_sensors
    env.episode_length_buf = torch.ones(1, dtype=torch.long)
    env.extras = {}
    env._reset_idx = lambda ids: None
    env._get_observations = lambda: {"policy": torch.zeros(1)}
    return env, renders


def _manager_env(*, visualizers, has_rtx_sensors: bool, num_rerenders: int):
    env = object.__new__(ManagerBasedEnv)
    env._is_closed = True
    env.cfg = SimpleNamespace(num_rerenders_on_reset=num_rerenders, wait_for_textures=False)
    env.recorder_manager = SimpleNamespace(
        record_pre_reset=lambda ids: None,
        record_post_reset=lambda ids: None,
    )
    env.scene = SimpleNamespace(write_data_to_sim=lambda: None)
    renders: list[int] = []
    env.sim = SimpleNamespace(
        visualizers=list(visualizers),
        forward=lambda: None,
        render=lambda: renders.append(1),
    )
    env.has_rtx_sensors = has_rtx_sensors
    env._reset_idx = lambda ids: None
    env.observation_manager = SimpleNamespace(compute=lambda update_history=False: {"policy": torch.zeros(1)})
    env.obs_buf = {}
    env.extras = {}
    env.scene.reset_to = lambda state, ids, is_relative=False: None
    return env, renders


def test_manager_reset_to_renders_visualizers_without_rtx_sensors():
    env, renders = _manager_env(visualizers=[object()], has_rtx_sensors=False, num_rerenders=0)
    env.reset_to({}, slice(None))
    assert renders, "env.reset_to() must submit visualizer poses after physics reset"


def test_direct_reset_renders_visualizers_without_rtx_sensors():
    env, renders = _direct_env(visualizers=[object()], has_rtx_sensors=False, num_rerenders=0)
    env.reset()
    assert renders, "env.reset() must submit visualizer poses after physics reset"


def test_manager_reset_renders_visualizers_without_rtx_sensors():
    env, renders = _manager_env(visualizers=[object()], has_rtx_sensors=False, num_rerenders=0)
    env.reset()
    assert renders, "env.reset() must submit visualizer poses after physics reset"


def test_direct_reset_skips_render_without_sensors_or_visualizers():
    env, renders = _direct_env(visualizers=[], has_rtx_sensors=False, num_rerenders=0)
    env.reset()
    assert renders == []


def test_direct_reset_keeps_rtx_rerender_count():
    env, renders = _direct_env(visualizers=[object()], has_rtx_sensors=True, num_rerenders=2)
    env.reset()
    assert renders == [1, 1]
