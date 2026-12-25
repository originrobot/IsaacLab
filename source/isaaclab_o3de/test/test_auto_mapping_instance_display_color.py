# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless: instance-proxy robot visuals keep authored displayColor.

Ant and Humanoid mappings export white GLB materials and leave the mapping
materials table empty. The live visuals are instance proxies whose only
authored color is displayColor. Dropping that fallback draws the default
white/gray GLB and washes the yellow bodies into the checker floor.
"""

from __future__ import annotations

import pytest
import torch  # noqa: F401  Windows: torch before pxr

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def _display_color(prim):
    from pxr import UsdGeom

    gprim = UsdGeom.Gprim(prim)
    if not gprim:
        return None
    attr = gprim.GetDisplayColorAttr()
    if not attr:
        return None
    value = attr.Get()
    if not value:
        return None
    rgb = value[0]
    return [float(rgb[0]), float(rgb[1]), float(rgb[2])]


@pytest.mark.parametrize("task", ["Isaac-Ant", "Isaac-Humanoid"])
def test_instance_proxy_robot_visuals_keep_authored_display_color(task):
    import gymnasium as gym
    from isaaclab_o3de.native.asset_catalog import build_auto_objects
    from isaaclab_o3de.native.train_native import parse_args, resolve_paths

    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    env_cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
    env_cfg.sim.visualizer_cfgs = []
    env = gym.make(task, cfg=env_cfg)
    try:
        sim = env.unwrapped.sim
        provider = sim.get_scene_data_provider()
        objects, proof, _pm, _tx = build_auto_objects(
            provider, sim.stage, provider.num_envs, resolve_paths(parse_args([])).project, sim.get_clone_plan()
        )
        visuals_by_body = {obj["path"]: obj["visuals"] for obj in objects}
        checked = 0
        for item in proof:
            body_visuals = visuals_by_body.get(item["path"], [])
            for index, evidence in enumerate(item.get("visuals") or []):
                usd_path = evidence.get("usd_path") or ""
                if "/Robot/" not in usd_path or index >= len(body_visuals):
                    continue
                prim = sim.stage.GetPrimAtPath(usd_path)
                assert prim and prim.IsInstanceProxy(), f"{usd_path} is not an instance proxy"
                color = _display_color(prim)
                assert color is not None, f"{usd_path} has no authored displayColor"
                payload = body_visuals[index].get("materials") or []
                assert any(entry.get("base_color") == pytest.approx(color, abs=1e-5) for entry in payload), (
                    f"{usd_path} did not bind displayColor {color}"
                )
                checked += 1
        assert checked > 0, f"{task} auto-mapping bound no robot visuals"
    finally:
        env.close()
