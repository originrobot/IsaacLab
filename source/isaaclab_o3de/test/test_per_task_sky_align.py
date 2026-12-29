# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Regression: map O3DE sky and lights from the current USD stage, not task names."""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def _stage_with_lights(lights: list[dict]):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    for item in lights:
        path = item["path"]
        if item["type"] == "DomeLight":
            light = UsdLux.DomeLight.Define(stage, path)
            if item.get("texture_file"):
                light.CreateTextureFileAttr(item["texture_file"])
        elif item["type"] == "DistantLight":
            light = UsdLux.DistantLight.Define(stage, path)
        else:
            raise AssertionError(item["type"])
        prim = light.GetPrim()
        prim.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(float(item["intensity"]))
        color = item.get("color", (1.0, 1.0, 1.0))
        prim.CreateAttribute("inputs:color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    return stage


def test_read_stage_lights_keeps_type_texture_color_intensity():
    from isaaclab_o3de.native.task_lighting import read_stage_lights

    stage = _stage_with_lights(
        [
            {
                "path": "/World/skyLight",
                "type": "DomeLight",
                "intensity": 750.0,
                "color": (1.0, 1.0, 1.0),
                "texture_file": "kloofendal_43d_clear_puresky_4k.hdr",
            }
        ]
    )
    lights = read_stage_lights(stage)
    assert len(lights) == 1
    assert lights[0]["type"] == "DomeLight"
    assert lights[0]["intensity"] == 750.0
    assert lights[0]["color"] == (1.0, 1.0, 1.0)
    assert "kloofendal_43d_clear_puresky" in lights[0]["texture_file"]


def test_textured_kloofendal_dome_uses_kloofendal_and_disables_sun():
    from isaaclab_o3de.native.task_lighting import plan_o3de_lighting, read_stage_lights

    stage = _stage_with_lights(
        [
            {
                "path": "/World/skyLight",
                "type": "DomeLight",
                "intensity": 750.0,
                "texture_file": (
                    "https://example.invalid/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr"
                ),
            }
        ]
    )
    plan = plan_o3de_lighting(read_stage_lights(stage))
    assert plan["mode"] == "kloofendal_dome"
    assert plan["use_sky_photo"] is True
    assert "kloofendal_43d_clear_puresky_4k.exr.streamingimage" in plan["skybox"]
    assert "kloofendal_43d_clear_puresky_4k_ibldiffuse.exr.streamingimage" in plan["diffuse"]
    assert "kloofendal_43d_clear_puresky_4k_iblspecular.exr.streamingimage" in plan["specular"]
    assert "goegap" not in plan["skybox"]
    assert plan["sun_enabled"] is False


def test_untextured_gray_dome_does_not_use_sky_photos():
    from isaaclab_o3de.native.task_lighting import plan_o3de_lighting, read_stage_lights

    stage = _stage_with_lights(
        [
            {
                "path": "/World/light",
                "type": "DomeLight",
                "intensity": 2500.0,
                "color": (0.75, 0.75, 0.75),
            }
        ]
    )
    plan = plan_o3de_lighting(read_stage_lights(stage))
    assert plan["mode"] == "uniform_dome"
    assert plan["use_sky_photo"] is False
    joined = " ".join([plan["skybox"], plan["diffuse"], plan["specular"]]).lower()
    assert "kloofendal" not in joined
    assert "goegap" not in joined
    assert "uniform_dome_r075_g075_b075" in joined
    assert plan["sun_enabled"] is False
    assert plan["dome_color"] == (0.75, 0.75, 0.75)


def test_directional_only_uses_sun_and_no_sky_photo():
    from isaaclab_o3de.native.task_lighting import plan_o3de_lighting, read_stage_lights

    stage = _stage_with_lights(
        [
            {
                "path": "/World/Light",
                "type": "DistantLight",
                "intensity": 2000.0,
                "color": (1.0, 1.0, 1.0),
            }
        ]
    )
    plan = plan_o3de_lighting(read_stage_lights(stage))
    assert plan["mode"] == "directional_only"
    assert plan["use_sky_photo"] is False
    joined = " ".join([plan["skybox"], plan["diffuse"], plan["specular"]]).lower()
    assert "kloofendal" not in joined
    assert "goegap" not in joined
    assert plan["sun_enabled"] is True
    assert plan["sun_color"] == (1.0, 1.0, 1.0)
    assert plan["isaac_directional_intensity"] == 2000.0
    assert plan["sun_intensity"] != 1.0 or plan["isaac_directional_intensity"] == 2000.0
    # Cartpole 2000 maps onto the previous Sun default 1.0 by the documented
    # uncalibrated scale isaac/2000. Other directional tasks must not stay at 1.0
    # unless their Isaac intensity is also 2000.
    assert plan["sun_intensity"] == pytest.approx(1.0)


def test_directional_intensity_follows_task_not_fixed_one():
    from isaaclab_o3de.native.task_lighting import plan_o3de_lighting, read_stage_lights

    stage = _stage_with_lights(
        [
            {
                "path": "/World/light",
                "type": "DistantLight",
                "intensity": 3000.0,
                "color": (0.75, 0.75, 0.75),
            }
        ]
    )
    plan = plan_o3de_lighting(read_stage_lights(stage))
    assert plan["sun_enabled"] is True
    assert plan["sun_color"] == (0.75, 0.75, 0.75)
    assert plan["sun_intensity"] == pytest.approx(1.5)
    assert plan["sun_intensity"] != 1.0


def test_untextured_dome_plus_directional_sets_both():
    from isaaclab_o3de.native.task_lighting import plan_o3de_lighting, read_stage_lights

    stage = _stage_with_lights(
        [
            {
                "path": "/World/Light",
                "type": "DomeLight",
                "intensity": 2000.0,
                "color": (0.75, 0.75, 0.75),
            },
            {
                "path": "/World/LightDirectional",
                "type": "DistantLight",
                "intensity": 200.0,
                "color": (1.0, 1.0, 1.0),
            },
        ]
    )
    plan = plan_o3de_lighting(read_stage_lights(stage))
    assert plan["mode"] == "uniform_dome_and_directional"
    assert plan["use_sky_photo"] is False
    assert plan["sun_enabled"] is True
    assert plan["sun_intensity"] == pytest.approx(0.1)
    joined = " ".join([plan["skybox"], plan["diffuse"], plan["specular"]]).lower()
    assert "kloofendal" not in joined
    assert "goegap" not in joined
