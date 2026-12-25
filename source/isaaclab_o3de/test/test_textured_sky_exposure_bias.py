# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Regression: textured HDR sky stays brighter than IBL so ACES does not crush blue sky."""

from __future__ import annotations

import math

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def _stage_with_lights(lights: list[dict]):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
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
        if "exposure" in item:
            prim.CreateAttribute("inputs:exposure", Sdf.ValueTypeNames.Float).Set(float(item["exposure"]))
    return stage


def test_textured_kloofendal_raises_sky_ev_and_keeps_ibl_on_intensity_reference():
    from isaaclab_o3de.native.task_lighting import (
        TEXTURED_SKY_EXPOSURE_BIAS,
        plan_o3de_lighting,
        read_stage_lights,
    )

    plan = plan_o3de_lighting(
        read_stage_lights(
            _stage_with_lights(
                [
                    {
                        "path": "/World/skyLight",
                        "type": "DomeLight",
                        "intensity": 750.0,
                        "texture_file": "kloofendal_43d_clear_puresky_4k.hdr",
                    }
                ]
            )
        )
    )
    assert plan["mode"] == "kloofendal_dome"
    assert plan["use_sky_photo"] is True
    # Intensity 750 stays the IBL EV 0 reference so ground and subjects keep
    # the previously aligned lighting. Sky EV is raised because Atom ACES
    # otherwise displays the linear HDR sky darker than OVRTX.
    assert plan["ibl_exposure"] == pytest.approx(0.0)
    assert plan["sky_exposure"] == pytest.approx(TEXTURED_SKY_EXPOSURE_BIAS)
    assert plan["sky_exposure"] > plan["ibl_exposure"]
    # Leaving sky EV at 0 is the pre-fix plan that rendered kloofendal blue
    # sky near RGB(84, 116, 157) instead of OVRTX RGB(139, 166, 194).
    assert plan["sky_exposure"] != pytest.approx(0.0)


def test_brighter_textured_dome_keeps_ibl_on_intensity_and_adds_sky_bias():
    from isaaclab_o3de.native.task_lighting import (
        TEXTURED_SKY_EXPOSURE_BIAS,
        plan_o3de_lighting,
        read_stage_lights,
    )

    plan = plan_o3de_lighting(
        read_stage_lights(
            _stage_with_lights(
                [
                    {
                        "path": "/World/skyLight",
                        "type": "DomeLight",
                        "intensity": 1500.0,
                        "texture_file": "kloofendal_43d_clear_puresky_4k.hdr",
                    }
                ]
            )
        )
    )
    assert plan["ibl_exposure"] == pytest.approx(1.0)
    assert plan["sky_exposure"] == pytest.approx(1.0 + TEXTURED_SKY_EXPOSURE_BIAS)


def test_untextured_and_directional_plans_do_not_take_textured_sky_bias():
    from isaaclab_o3de.native.task_lighting import (
        UNTEXTURED_IBL_EXPOSURE_BIAS,
        plan_o3de_lighting,
        read_stage_lights,
    )

    gray = plan_o3de_lighting(
        read_stage_lights(
            _stage_with_lights(
                [
                    {
                        "path": "/World/light",
                        "type": "DomeLight",
                        "intensity": 3000.0,
                        "color": (0.75, 0.75, 0.75),
                    }
                ]
            )
        )
    )
    directional = plan_o3de_lighting(
        read_stage_lights(
            _stage_with_lights(
                [
                    {
                        "path": "/World/Light",
                        "type": "DistantLight",
                        "intensity": 3000.0,
                    }
                ]
            )
        )
    )
    sky = math.log2(3000.0 / 750.0)
    assert gray["sky_exposure"] == pytest.approx(sky)
    assert gray["ibl_exposure"] == pytest.approx(sky - UNTEXTURED_IBL_EXPOSURE_BIAS)
    assert directional["mode"] == "directional_only"
    assert directional["sky_exposure"] == pytest.approx(0.0)
    assert directional["ibl_exposure"] == pytest.approx(0.0)
