# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Read Isaac Lab lights from the live USD stage and plan O3DE sky / IBL / sun.

The mapped O3DE scene excludes LightCfg assets. The Isaac Lab USD stage still
keeps the spawned DomeLight / DistantLight prims, so lighting is taken from
that stage rather than from a hardcoded gym task id.

Brightness: Isaac Lab intensity and O3DE exposure are different quantities.
This module copies color, records Isaac intensity, and maps directional
intensity with the uncalibrated scale ``o3de = isaac / 2000``. Dome / IBL
exposure stays at the level default 0. Brightness has not been compared
against Isaac Lab renders.
"""

from __future__ import annotations

import json
from typing import Any

KLOOFENDAL_TOKEN = "kloofendal_43d_clear_puresky"
KLOOFENDAL_SKYBOX = "assets/lightingpresets/kloofendal_43d_clear_puresky_4k.exr.streamingimage"
KLOOFENDAL_DIFFUSE = "assets/lightingpresets/kloofendal_43d_clear_puresky_4k_ibldiffuse.exr.streamingimage"
KLOOFENDAL_SPECULAR = "assets/lightingpresets/kloofendal_43d_clear_puresky_4k_iblspecular.exr.streamingimage"

# Uncalibrated: Cartpole DistantLight intensity 2000 -> previous IsaacLabEmpty Sun 1.0.
DIRECTIONAL_INTENSITY_SCALE = 2000.0

BRIGHTNESS_NOTE = (
    "Isaac Lab light intensity is recorded and directional intensity is scaled by "
    "isaac/2000 onto O3DE Sun intensity. Dome/IBL exposure stays 0. This is not a "
    "photometric match; brightness has not been compared with Isaac Lab."
)

# Uniform products baked for the untextured dome colors present in the registered
# task inventory, plus black for directional-only (no sky photo).
UNIFORM_COLOR_KEYS = {
    (0.75, 0.75, 0.75),
    (0.9, 0.9, 0.9),
    (1.0, 1.0, 1.0),
    (0.8, 0.8, 0.8),
    (0.75, 0.8, 1.0),
    (0.0, 0.0, 0.0),
}


class TaskLightingError(RuntimeError):
    """Fail-closed lighting alignment error."""


def _as_rgb(value: Any) -> tuple[float, float, float]:
    if value is None:
        return (1.0, 1.0, 1.0)
    try:
        return (float(value[0]), float(value[1]), float(value[2]))
    except Exception:
        pass
    if hasattr(value, "__iter__") and not isinstance(value, (str, bytes)):
        rgb = tuple(float(x) for x in value)
        if len(rgb) >= 3:
            return (rgb[0], rgb[1], rgb[2])
    raise TaskLightingError(f"light color is not RGB: {value!r}")


def _as_texture_path(value: Any) -> str:
    if value is None:
        return ""
    if hasattr(value, "path"):
        return str(value.path or "")
    text = str(value).strip()
    if text in {"", "None"}:
        return ""
    return text


def _round_color(color: tuple[float, float, float]) -> tuple[float, float, float]:
    return (round(float(color[0]), 2), round(float(color[1]), 2), round(float(color[2]), 2))


def uniform_asset_stem(color: tuple[float, float, float]) -> str:
    r, g, b = _round_color(color)
    return "uniform_dome_r{:03d}_g{:03d}_b{:03d}".format(
        int(round(r * 100.0)),
        int(round(g * 100.0)),
        int(round(b * 100.0)),
    )


def uniform_products(color: tuple[float, float, float]) -> dict[str, str]:
    stem = uniform_asset_stem(color)
    prefix = f"assets/lightingpresets/{stem}"
    return {
        "skybox": f"{prefix}.exr.streamingimage",
        "diffuse": f"{prefix}_ibldiffuse.exr.streamingimage",
        "specular": f"{prefix}_iblspecular.exr.streamingimage",
        "stem": stem,
    }


def read_stage_lights(stage: Any) -> list[dict[str, Any]]:
    """Return DomeLight / DistantLight prims still present on the USD stage."""
    if stage is None:
        raise TaskLightingError("USD stage is missing; cannot read task lights")
    lights: list[dict[str, Any]] = []
    for prim in stage.Traverse():
        type_name = str(prim.GetTypeName())
        if type_name not in {"DomeLight", "DistantLight"}:
            continue
        intensity_attr = prim.GetAttribute("inputs:intensity")
        color_attr = prim.GetAttribute("inputs:color")
        texture_attr = prim.GetAttribute("inputs:texture:file")
        intensity = float(intensity_attr.Get()) if intensity_attr and intensity_attr.HasAuthoredValue() else 1.0
        color = _as_rgb(color_attr.Get() if color_attr and color_attr.HasAuthoredValue() else None)
        texture = ""
        if type_name == "DomeLight" and texture_attr and texture_attr.HasAuthoredValue():
            texture = _as_texture_path(texture_attr.Get())
        lights.append(
            {
                "path": str(prim.GetPath()),
                "type": type_name,
                "intensity": intensity,
                "color": color,
                "texture_file": texture,
            }
        )
    return lights


def plan_o3de_lighting(lights: list[dict[str, Any]]) -> dict[str, Any]:
    """Plan O3DE sky, IBL and Sun from lights read off the current stage."""
    domes = [item for item in lights if item.get("type") == "DomeLight"]
    directionals = [item for item in lights if item.get("type") == "DistantLight"]
    if not domes and not directionals:
        raise TaskLightingError("USD stage has no DomeLight or DistantLight to align")
    if len(domes) > 1:
        raise TaskLightingError(f"multiple DomeLight prims are not supported: {[d['path'] for d in domes]}")
    if len(directionals) > 1:
        raise TaskLightingError(
            f"multiple DistantLight prims are not supported: {[d['path'] for d in directionals]}"
        )

    dome = domes[0] if domes else None
    directional = directionals[0] if directionals else None
    texture = str((dome or {}).get("texture_file") or "")
    textured = bool(texture)
    kloofendal = KLOOFENDAL_TOKEN in texture.replace("\\", "/").lower()

    plan: dict[str, Any] = {
        "source": "usd_stage",
        "lights": lights,
        "brightness_note": BRIGHTNESS_NOTE,
        "brightness_compared_with_isaac_lab": False,
        "sky_exposure": 0.0,
        "ibl_exposure": 0.0,
        "sun_enabled": False,
        "sun_color": (1.0, 1.0, 1.0),
        "sun_intensity": 0.0,
        "isaac_directional_intensity": None,
        "isaac_dome_intensity": None,
        "dome_color": None,
        "use_sky_photo": False,
        "skybox": "",
        "diffuse": "",
        "specular": "",
    }

    if dome is not None:
        plan["isaac_dome_intensity"] = float(dome["intensity"])
        plan["dome_color"] = tuple(float(x) for x in dome["color"])

    if directional is not None:
        plan["sun_enabled"] = True
        plan["sun_color"] = tuple(float(x) for x in directional["color"])
        plan["isaac_directional_intensity"] = float(directional["intensity"])
        plan["sun_intensity"] = float(directional["intensity"]) / DIRECTIONAL_INTENSITY_SCALE

    if dome is not None and textured:
        if not kloofendal:
            raise TaskLightingError(
                "textured DomeLight is not kloofendal_43d_clear_puresky; "
                f"refusing to keep a mismatched sky photo ({texture})"
            )
        if directional is not None:
            raise TaskLightingError("kloofendal DomeLight tasks in this inventory have no DistantLight")
        plan["mode"] = "kloofendal_dome"
        plan["use_sky_photo"] = True
        plan["skybox"] = KLOOFENDAL_SKYBOX
        plan["diffuse"] = KLOOFENDAL_DIFFUSE
        plan["specular"] = KLOOFENDAL_SPECULAR
        plan["sun_enabled"] = False
        plan["sun_intensity"] = 0.0
        return plan

    if dome is not None:
        color = _round_color(tuple(float(x) for x in dome["color"]))
        if color not in UNIFORM_COLOR_KEYS:
            raise TaskLightingError(
                f"no baked uniform sky product for dome color {color}; "
                "refusing to keep kloofendal/goegap photos"
            )
        products = uniform_products(color)
        plan["use_sky_photo"] = False
        plan["skybox"] = products["skybox"]
        plan["diffuse"] = products["diffuse"]
        plan["specular"] = products["specular"]
        plan["mode"] = "uniform_dome_and_directional" if directional is not None else "uniform_dome"
        if directional is None:
            plan["sun_enabled"] = False
            plan["sun_intensity"] = 0.0
        return plan

    # Directional only: no sky photo, black uniform environment, Sun carries the light.
    products = uniform_products((0.0, 0.0, 0.0))
    plan["mode"] = "directional_only"
    plan["use_sky_photo"] = False
    plan["skybox"] = products["skybox"]
    plan["diffuse"] = products["diffuse"]
    plan["specular"] = products["specular"]
    plan["sun_enabled"] = True
    return plan


def native_descriptor(plan: dict[str, Any]) -> str:
    payload = {
        "skybox": plan["skybox"],
        "diffuse": plan["diffuse"],
        "specular": plan["specular"],
        "sky_exposure": float(plan["sky_exposure"]),
        "ibl_exposure": float(plan["ibl_exposure"]),
        "sun_enabled": bool(plan["sun_enabled"]),
        "sun_color": [float(x) for x in plan["sun_color"]],
        "sun_intensity": float(plan["sun_intensity"]),
        "mode": plan["mode"],
        "use_sky_photo": bool(plan["use_sky_photo"]),
    }
    return json.dumps(payload, separators=(",", ":"))


def apply_stage_lighting(stage: Any, native: Any, *, ticks: int = 30, tick_fn=None) -> dict[str, Any]:
    """Read the current stage, apply the plan on NativeHost, and return readback."""
    lights = read_stage_lights(stage)
    plan = plan_o3de_lighting(lights)
    if native is None or not hasattr(native, "apply_task_lighting"):
        raise TaskLightingError("NativeHost has no apply_task_lighting; rebuild IsaacLabBridge.NativeHost")
    native.apply_task_lighting(native_descriptor(plan))
    pump = tick_fn
    if pump is None and hasattr(native, "tick"):
        pump = native.tick
    if callable(pump):
        for _ in range(int(ticks)):
            pump()
    readback = {}
    if hasattr(native, "get_task_lighting"):
        raw = native.get_task_lighting()
        readback = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
    return {"plan": plan, "readback": readback, "lights": lights}
