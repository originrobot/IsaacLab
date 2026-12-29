# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Behavioral regression for the real random_agent CLI preset path.

r10 failed after Game was already listening, at Hydra config resolution, with::

    ValueError: Unknown preset 'o3de' for <root>.
    Available: ['kit', 'newton_gl', 'newton_rtx', 'rerun', 'viser', 'none', 'default'].

That error is raised by the typed visualizer preset resolver inside
``resolve_task_config``, before ``launch_simulation`` or ``gym.make``.
``validate_launch`` already accepts ``o3de``; these tests go through the same
``setup_preset_cli`` + ``resolve_task_config`` path ``simple_agents`` uses, and
must not start Kit, Game, or a simulator.
"""

from __future__ import annotations

import argparse

import pytest
from isaaclab_o3de.visualizers import O3DEBackendCfg
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

from isaaclab.app import add_launcher_args

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

# Exact task tokens from r10 (user-facing equivalent: python -m isaaclab random_agent ...).
R10_ARGV = [
    "--task",
    "Isaac-Lift-Franka",
    "--num_envs",
    "4",
    "--max_steps",
    "1200",
    "--viz",
    "o3de",
    "physics=newton_mjwarp",
]


def _parse_like_random_agent(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """Mirror ``simple_agents._parse_args`` enough to reach Hydra preset resolution."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--disable_fabric", action="store_true", default=False)
    parser.add_argument("--num_envs", type=int, default=None)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    add_launcher_args(parser)
    parser.set_defaults(device=None)
    return setup_preset_cli(parser, argv)


def test_setup_preset_cli_canonicalizes_r10_viz_o3de_argv():
    args, overrides = _parse_like_random_agent(R10_ARGV)
    assert args.task == "Isaac-Lift-Franka"
    assert args.num_envs == 4
    assert args.max_steps == 1200
    assert "visualizer=o3de" in overrides
    assert "physics=newton_mjwarp" in overrides


def test_resolve_task_config_selects_o3de_backend_without_launching_simulation():
    args, overrides = _parse_like_random_agent(R10_ARGV)
    env_cfg, _agent_cfg = resolve_task_config(args.task, "", overrides=overrides)
    viewers = list(getattr(env_cfg.sim, "visualizer_cfgs", ()) or ())
    assert viewers, "visualizer=o3de must install a visualizer cfg"
    backends = []
    for viewer in viewers:
        backend = viewer.backend
        backends.extend(backend if isinstance(backend, list) else [backend])
    assert any(isinstance(backend, O3DEBackendCfg) for backend in backends)
    assert "o3de" in [getattr(backend, "visualizer_type", None) for backend in backends]