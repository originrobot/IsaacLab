# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless: Fourbar auto-mapping must render authored visual colors, not colliders.

Newton hides CollisionAPI shapes when a body already has visual geometry.
Fourbar collision cubes stay USD-visible with no displayColor, while the
visual cubes author orange, blue, gray, and dark display colors. Binding the
colliders, or leaving the visual cubes on the white GLB default, washes the
links into the gray dome.
"""

from __future__ import annotations

import pytest
import torch  # noqa: F401  Windows: torch before pxr

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

VISUALS = {
    "/World/envs/env_0/Robot/ground_link/visuals/mesh_0": (0.92, 0.59, 0.20),
    "/World/envs/env_0/Robot/crank/visuals/mesh_0": (0.35, 0.51, 0.69),
    "/World/envs/env_0/Robot/coupler/visuals/mesh_0": (0.48, 0.48, 0.48),
    "/World/envs/env_0/Robot/coupler/pole/visuals/mesh_0": (0.12, 0.14, 0.30),
    "/World/envs/env_0/Robot/rocker/visuals/mesh_0": (0.35, 0.51, 0.69),
}
COLLIDERS = (
    "/World/envs/env_0/Robot/ground_link/collisions/mesh_0",
    "/World/envs/env_0/Robot/crank/collisions/mesh_0",
    "/World/envs/env_0/Robot/coupler/collisions/mesh_0",
    "/World/envs/env_0/Robot/rocker/collisions/mesh_0",
)


def test_fourbar_auto_objects_skip_colliders_and_keep_visual_display_color():
    import gymnasium as gym
    from isaaclab_o3de.native.asset_catalog import build_auto_objects
    from isaaclab_o3de.native.train_native import parse_args, resolve_paths

    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    env_cfg = parse_env_cfg("Isaac-Fourbar-Pole-Swingup", device="cuda:0", num_envs=1)
    env_cfg.sim.visualizer_cfgs = []
    env = gym.make("Isaac-Fourbar-Pole-Swingup", cfg=env_cfg)
    try:
        sim = env.unwrapped.sim
        provider = sim.get_scene_data_provider()
        objects, proof, _pm, _tx = build_auto_objects(
            provider, sim.stage, provider.num_envs, resolve_paths(parse_args([])).project, sim.get_clone_plan()
        )
        usd_paths = []
        materials_by_usd = {}
        visuals_by_body = {obj["path"]: obj["visuals"] for obj in objects}
        for item in proof:
            body_visuals = visuals_by_body.get(item["path"], [])
            for index, evidence in enumerate(item.get("visuals") or []):
                usd_path = evidence.get("usd_path")
                if not usd_path:
                    continue
                usd_paths.append(usd_path)
                if index < len(body_visuals):
                    materials_by_usd[usd_path] = body_visuals[index].get("materials") or []
        for collider in COLLIDERS:
            assert collider not in usd_paths, f"auto-mapping bound hidden collider {collider}"
        for visual, color in VISUALS.items():
            assert visual in usd_paths, f"auto-mapping omitted visual {visual}"
            payload = materials_by_usd.get(visual) or []
            assert any(entry.get("base_color") == pytest.approx(list(color), abs=1e-5) for entry in payload), (
                f"{visual} did not bind displayColor {color}"
            )
    finally:
        env.close()
