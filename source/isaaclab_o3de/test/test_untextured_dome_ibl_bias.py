# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Regression: untextured DomeLight keeps sky EV and lowers only IBL EV."""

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


def test_untextured_gray_dome_keeps_sky_ev_and_lowers_ibl_only():
    from isaaclab_o3de.native.task_lighting import (
        UNTEXTURED_IBL_EXPOSURE_BIAS,
        plan_o3de_lighting,
        read_stage_lights,
    )

    plan = plan_o3de_lighting(
        read_stage_lights(
            _stage_with_lights(
                [
                    {
                        "path": "/World/Light",
                        "type": "DomeLight",
                        "intensity": 2000.0,
                        "color": (0.75, 0.75, 0.75),
                    }
                ]
            )
        )
    )
    sky = math.log2(2000.0 / 750.0)
    assert plan["mode"] == "uniform_dome"
    assert plan["use_sky_photo"] is False
    # Sky stays on the Lift 750 reference so the uniform background is not darkened.
    assert plan["sky_exposure"] == pytest.approx(sky)
    assert plan["ibl_exposure"] == pytest.approx(sky - UNTEXTURED_IBL_EXPOSURE_BIAS)
    assert plan["ibl_exposure"] < plan["sky_exposure"]
    # Reusing a 2000 sky reference would drop Direct Ant/Humanoid sky EV to 0 and
    # make O3DE darker than OVRTX.
    assert plan["sky_exposure"] != pytest.approx(0.0)


def test_untextured_dome_3000_keeps_sky_ev_two_and_biases_ibl():
    from isaaclab_o3de.native.task_lighting import (
        UNTEXTURED_IBL_EXPOSURE_BIAS,
        plan_o3de_lighting,
        read_stage_lights,
    )

    plan = plan_o3de_lighting(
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
    assert plan["sky_exposure"] == pytest.approx(2.0)
    assert plan["ibl_exposure"] == pytest.approx(2.0 - UNTEXTURED_IBL_EXPOSURE_BIAS)


def test_textured_kloofendal_raises_sky_ev_and_keeps_ibl_ev():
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
    assert plan["sky_exposure"] == pytest.approx(TEXTURED_SKY_EXPOSURE_BIAS)
    assert plan["ibl_exposure"] == pytest.approx(0.0)


def test_directional_only_does_not_apply_untextured_ibl_bias():
    from isaaclab_o3de.native.task_lighting import plan_o3de_lighting, read_stage_lights

    plan = plan_o3de_lighting(
        read_stage_lights(
            _stage_with_lights(
                [
                    {
                        "path": "/World/light",
                        "type": "DistantLight",
                        "intensity": 3000.0,
                        "color": (0.75, 0.75, 0.75),
                    }
                ]
            )
        )
    )
    assert plan["mode"] == "directional_only"
    assert plan["sky_exposure"] == pytest.approx(0.0)
    assert plan["ibl_exposure"] == pytest.approx(0.0)
