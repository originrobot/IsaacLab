# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless: mapping-file scenes must spawn unpublished GroundPlane static objects.

``lift_franka.json`` already lists ``/World/GroundPlane/Environment/Geometry``.
Newton does not publish that prim, so mapping-file ``build_objects`` must bind
it as a spawn-once visual. Otherwise the checkerboard ground never reaches
NativeHost and the viewport shows only the sky.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch  # noqa: F401  Windows: torch before pxr
from isaaclab_o3de.native.provider import NativeSceneBinding
from isaaclab_o3de.visualizers.clone_source_visuals import build_objects

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

MAPPING = Path(r"C:\Users\cloud.jin\Workspace\IsaacLabO3DEProject-ptc17\mappings_v2.7\lift_franka.json")
PROJECT = Path(r"C:\Users\cloud.jin\Workspace\IsaacLabO3DEProject-ptc17")
GROUND = "/World/GroundPlane/Environment/Geometry"


def test_mapping_file_build_objects_includes_unpublished_ground_plane():
    import gymnasium as gym

    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    env_cfg = parse_env_cfg("Isaac-Lift-Franka", device="cuda:0", num_envs=1)
    env_cfg.sim.visualizer_cfgs = []
    env = gym.make("Isaac-Lift-Franka", cfg=env_cfg)
    try:
        sim = env.unwrapped.sim
        provider = sim.get_scene_data_provider()
        published = list(provider.backend.transform_paths)
        assert GROUND not in published
        mapping = json.loads(MAPPING.read_text(encoding="utf-8-sig"))
        static_paths = [
            visual["prim_path"] for obj in mapping.get("static_objects", []) for visual in obj.get("visuals", [])
        ]
        assert GROUND in static_paths
        objects, proof = build_objects(
            provider, sim.stage, mapping, provider.num_envs, PROJECT, plan=sim.get_clone_plan()
        )
        by_path = {obj["path"]: obj for obj in objects}
        assert GROUND in by_path, "mapping-file build_objects omitted unpublished GroundPlane"
        scales = [visual.get("scale", [1.0, 1.0, 1.0]) for visual in by_path[GROUND]["visuals"]]
        assert any(scale[0] == pytest.approx(100.0) and scale[1] == pytest.approx(100.0) for scale in scales)
        materials = [visual.get("materials") or [] for visual in by_path[GROUND]["visuals"]]
        assert any(any(entry.get("base_color_texture") for entry in payload) for payload in materials), (
            "GroundPlane checker texture was not bound"
        )
        assert any(item.get("path") == GROUND for item in proof)
        binding = NativeSceneBinding(provider, objects)
        assert GROUND in binding.paths
        frame = binding.snapshot()
        assert GROUND not in frame.paths
    finally:
        env.close()
