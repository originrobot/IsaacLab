# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Regression: remaining per-task sky/light gaps after the first alignment pass."""

from __future__ import annotations

import math

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

CARTPOLE_LIGHT_ORIENTATION_XYZW = (
    -0.14644663035869598,
    -0.3535534143447876,
    -0.3535534143447876,
    0.8535533547401428,
)
RENDER_BENCHMARK_LIGHT_ROT_XYZW = (0.3251, 0.3251, 0.0, 0.8881)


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
        orient_xyzw = item.get("orient_xyzw")
        if orient_xyzw is not None:
            x, y, z, w = (float(v) for v in orient_xyzw)
            xform = UsdGeom.Xformable(prim)
            xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))
            xform.AddOrientOp().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
            xform.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))
    return stage


def _usd_distant_world_direction(stage, path: str) -> tuple[float, float, float]:
    from pxr import Gf, UsdGeom

    prim = stage.GetPrimAtPath(path)
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    direction = matrix.TransformDir(Gf.Vec3d(0.0, 0.0, -1.0)).GetNormalized()
    return (float(direction[0]), float(direction[1]), float(direction[2]))


def _rotate_local_plus_y(quat_xyzw: tuple[float, float, float, float]) -> tuple[float, float, float]:
    x, y, z, w = (float(v) for v in quat_xyzw)
    # q * (0, 1, 0) * q^{-1}
    uv = (
        y * 0.0 - z * 1.0,
        z * 0.0 - x * 0.0,
        x * 1.0 - y * 0.0,
    )
    uuv = (
        y * uv[2] - z * uv[1],
        z * uv[0] - x * uv[2],
        x * uv[1] - y * uv[0],
    )
    return (
        0.0 + 2.0 * (w * uv[0] + uuv[0]),
        1.0 + 2.0 * (w * uv[1] + uuv[1]),
        0.0 + 2.0 * (w * uv[2] + uuv[2]),
    )


def test_read_stage_lights_records_exposure_and_distant_world_direction():
    from isaaclab_o3de.native.task_lighting import read_stage_lights

    stage = _stage_with_lights(
        [
            {
                "path": "/World/Light",
                "type": "DistantLight",
                "intensity": 2000.0,
                "exposure": 1.0,
                "orient_xyzw": CARTPOLE_LIGHT_ORIENTATION_XYZW,
            }
        ]
    )
    lights = read_stage_lights(stage)
    expected = _usd_distant_world_direction(stage, "/World/Light")
    assert lights[0]["exposure"] == 1.0
    assert lights[0]["world_direction"] == pytest.approx(expected, abs=1e-5)
    assert lights[0]["world_direction"] != pytest.approx((0.0, 0.0, -1.0), abs=1e-3)


def test_identity_distant_light_points_world_minus_z():
    from isaaclab_o3de.native.task_lighting import read_stage_lights

    stage = _stage_with_lights(
        [{"path": "/World/light", "type": "DistantLight", "intensity": 3000.0, "color": (0.75, 0.75, 0.75)}]
    )
    lights = read_stage_lights(stage)
    assert lights[0]["world_direction"] == pytest.approx((0.0, 0.0, -1.0), abs=1e-6)


def test_sun_rotation_maps_local_plus_y_onto_cartpole_direction():
    from isaaclab_o3de.native.task_lighting import plan_o3de_lighting, read_stage_lights

    stage = _stage_with_lights(
        [
            {
                "path": "/World/Light",
                "type": "DistantLight",
                "intensity": 2000.0,
                "orient_xyzw": CARTPOLE_LIGHT_ORIENTATION_XYZW,
            }
        ]
    )
    expected = _usd_distant_world_direction(stage, "/World/Light")
    plan = plan_o3de_lighting(read_stage_lights(stage))
    assert plan["sun_set_rotation"] is True
    mapped = _rotate_local_plus_y(tuple(plan["sun_rotation_xyzw"]))
    assert mapped == pytest.approx(expected, abs=1e-5)


def test_sun_rotation_maps_render_benchmark_directional():
    from isaaclab_o3de.native.task_lighting import plan_o3de_lighting, read_stage_lights

    stage = _stage_with_lights(
        [
            {
                "path": "/World/LightDirectional",
                "type": "DistantLight",
                "intensity": 200.0,
                "orient_xyzw": RENDER_BENCHMARK_LIGHT_ROT_XYZW,
            }
        ]
    )
    expected = _usd_distant_world_direction(stage, "/World/LightDirectional")
    plan = plan_o3de_lighting(read_stage_lights(stage))
    mapped = _rotate_local_plus_y(tuple(plan["sun_rotation_xyzw"]))
    assert mapped == pytest.approx(expected, abs=1e-5)


def test_dome_only_does_not_request_sun_rotation():
    from isaaclab_o3de.native.task_lighting import plan_o3de_lighting, read_stage_lights

    stage = _stage_with_lights(
        [
            {
                "path": "/World/skyLight",
                "type": "DomeLight",
                "intensity": 750.0,
                "texture_file": "kloofendal_43d_clear_puresky_4k.hdr",
            }
        ]
    )
    plan = plan_o3de_lighting(read_stage_lights(stage))
    assert plan["sun_enabled"] is False
    assert plan["sun_set_rotation"] is False


def test_dome_exposure_follows_effective_intensity_from_lift_reference():
    from isaaclab_o3de.native.task_lighting import (
        TEXTURED_SKY_EXPOSURE_BIAS,
        plan_o3de_lighting,
        read_stage_lights,
    )

    lift = plan_o3de_lighting(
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
    brighter = plan_o3de_lighting(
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
    exposed = plan_o3de_lighting(
        read_stage_lights(
            _stage_with_lights(
                [
                    {
                        "path": "/World/light",
                        "type": "DomeLight",
                        "intensity": 750.0,
                        "exposure": 1.0,
                        "color": (0.75, 0.75, 0.75),
                    }
                ]
            )
        )
    )
    assert lift["sky_exposure"] == pytest.approx(TEXTURED_SKY_EXPOSURE_BIAS)
    assert lift["ibl_exposure"] == pytest.approx(0.0)
    assert brighter["sky_exposure"] == pytest.approx(1.0 + TEXTURED_SKY_EXPOSURE_BIAS)
    assert brighter["ibl_exposure"] == pytest.approx(1.0)
    assert exposed["sky_exposure"] == pytest.approx(1.0)


def test_directional_exposure_scales_sun_intensity():
    from isaaclab_o3de.native.task_lighting import plan_o3de_lighting, read_stage_lights

    plan = plan_o3de_lighting(
        read_stage_lights(
            _stage_with_lights(
                [
                    {
                        "path": "/World/Light",
                        "type": "DistantLight",
                        "intensity": 2000.0,
                        "exposure": 1.0,
                    }
                ]
            )
        )
    )
    assert plan["sun_intensity"] == pytest.approx(2.0)


def test_non_kloofendal_hdr_maps_to_named_products():
    from isaaclab_o3de.native.task_lighting import plan_o3de_lighting, read_stage_lights

    stage = _stage_with_lights(
        [
            {
                "path": "/World/Light",
                "type": "DomeLight",
                "intensity": 3000.0,
                "color": (0.75, 0.75, 0.75),
                "texture_file": (
                    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
                    "Assets/Isaac/6.2/NVIDIA/Assets/Skies/Cloudy/lakeside_4k.hdr"
                ),
            }
        ]
    )
    plan = plan_o3de_lighting(read_stage_lights(stage))
    joined = " ".join([plan["skybox"], plan["diffuse"], plan["specular"]]).lower()
    assert plan["mode"] == "textured_dome"
    assert "lakeside_4k" in joined
    assert "kloofendal" not in joined
    assert "goegap" not in joined
    assert plan["use_sky_photo"] is True


def test_continuous_random_dome_color_does_not_fail_or_use_sky_photos():
    from isaaclab_o3de.native.task_lighting import plan_o3de_lighting, read_stage_lights

    stage = _stage_with_lights(
        [
            {
                "path": "/World/Light",
                "type": "DomeLight",
                "intensity": 4200.0,
                "color": (0.62, 0.81, 0.55),
            }
        ]
    )
    plan = plan_o3de_lighting(read_stage_lights(stage))
    joined = " ".join([plan["skybox"], plan["diffuse"], plan["specular"]]).lower()
    assert plan["mode"] == "uniform_dome"
    assert "kloofendal" not in joined
    assert "goegap" not in joined
    assert "uniform_dome_" in joined
    assert plan["sun_enabled"] is False
    assert plan["sky_exposure"] == pytest.approx(math.log2(4200.0 / 750.0))


def test_light_fingerprint_changes_when_reset_randomizes_texture():
    from isaaclab_o3de.native.task_lighting import lights_fingerprint, read_stage_lights

    stage = _stage_with_lights(
        [
            {
                "path": "/World/Light",
                "type": "DomeLight",
                "intensity": 3000.0,
                "color": (0.75, 0.75, 0.75),
            }
        ]
    )
    before = lights_fingerprint(read_stage_lights(stage))
    prim = stage.GetPrimAtPath("/World/Light")
    prim.GetAttribute("inputs:texture:file").Set("lakeside_4k.hdr")
    prim.GetAttribute("inputs:intensity").Set(1800.0)
    after = lights_fingerprint(read_stage_lights(stage))
    assert before != after


def test_apply_if_changed_skips_native_when_lights_are_unchanged():
    from isaaclab_o3de.native.task_lighting import apply_stage_lighting_if_changed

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

    class _Native:
        def __init__(self):
            self.calls = 0
            self.last = None

        def apply_task_lighting(self, descriptor: str) -> None:
            self.calls += 1
            self.last = descriptor

        def get_task_lighting(self) -> str:
            return "{}"

        def tick(self) -> None:
            return None

    native = _Native()
    first = apply_stage_lighting_if_changed(stage, native, previous=None, ticks=0)
    second = apply_stage_lighting_if_changed(stage, native, previous=first, ticks=0)
    assert native.calls == 1
    assert second["applied"] is False
    prim = stage.GetPrimAtPath("/World/light")
    prim.GetAttribute("inputs:intensity").Set(1500.0)
    third = apply_stage_lighting_if_changed(stage, native, previous=second, ticks=0)
    assert native.calls == 2
    assert third["applied"] is True
