# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Read Isaac Lab lights from the live USD stage and plan O3DE sky / IBL / sun.

The mapped O3DE scene excludes LightCfg assets. The Isaac Lab USD stage still
keeps the spawned DomeLight / DistantLight prims, so lighting is taken from
that stage rather than from a hardcoded gym task id.

Brightness conversion (not compared with Isaac Lab renders on this machine):

* USD effective intensity is ``intensity * 2 ** exposure``. Dome color on an
  untextured light is baked into the uniform EXR, so it is not multiplied into
  exposure a second time. Textured dome color scales the HDR, so its Rec. 709
  luminance is multiplied into the effective intensity.
* Dome / sky exposure in EV is ``log2(effective / 750)``. The 750 reference is
  Isaac-Lift-Franka's kloofendal DomeLight intensity, which stays at EV 0 so
  that previously accepted sky photo keeps the same exposure. Other dome
  intensities, including Reach 2500, change EV and therefore change brightness.
* Untextured DomeLight keeps that sky EV so the uniform background stays aligned
  with OVRTX. IBL EV is 0.10 lower than sky EV, which restores subject contrast
  on washed Direct scenes without darkening the sky. Textured domes keep IBL EV
  on the intensity reference and raise only sky EV by 0.90, because Atom ACES
  otherwise displays the linear HDR sky darker than OVRTX.
* Directional effective intensity maps to Sun intensity by ``effective / 2000``.
  Cartpole 2000 / exposure 0 stays at Sun 1.0, matching the previous accepted
  Cartpole readback. Atom converts the DirectionalLight intensity mode to Lux
  in the shader; this scale is a documented ratio, not a photometric match.

Sun orientation: USD DistantLight emits along local -Z. The prim world
transform rotates that axis into a world direction. O3DE DirectionalLight
shines along the entity local +Y. The Sun quaternion is built so local +Y
equals the USD world direction. Roll around that axis is free: local +Z is
kept as close as possible to world +Z, unless the light is nearly vertical,
in which case world +X is the secondary axis. Dome-only tasks leave the
IsaacLabEmpty Sun transform unchanged.

Random untextured dome colors that are not one of the six previously baked
inventory colors are quantized to 0.001 and baked as a uniform linear EXR
with the same IBLSkybox preset. Atom HDRiSkybox and IBL expose EV only, not
an RGB tint, so a new color needs its own products. Unknown HDR filenames
still fail closed and do not fall back to kloofendal or goegap.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

KLOOFENDAL_TOKEN = "kloofendal_43d_clear_puresky"
KLOOFENDAL_SKYBOX = "assets/lightingpresets/kloofendal_43d_clear_puresky_4k.exr.streamingimage"
KLOOFENDAL_DIFFUSE = "assets/lightingpresets/kloofendal_43d_clear_puresky_4k_ibldiffuse.exr.streamingimage"
KLOOFENDAL_SPECULAR = "assets/lightingpresets/kloofendal_43d_clear_puresky_4k_iblspecular.exr.streamingimage"

# Cartpole DistantLight intensity 2000 / exposure 0 -> previous Sun 1.0.
DIRECTIONAL_INTENSITY_SCALE = 2000.0
# Isaac-Lift-Franka kloofendal DomeLight intensity; keeps that task at EV 0.
DOME_REFERENCE_INTENSITY = 750.0
# Untextured DomeLight: keep sky EV, lower only IBL so subjects are not washed
# into the already-aligned uniform background.
UNTEXTURED_IBL_EXPOSURE_BIAS = 0.10
# Textured DomeLight: keep IBL EV on the intensity reference, raise only sky EV.
# Atom ACES maps the linear kloofendal sky to about RGB(84, 116, 157); OVRTX
# shows about RGB(139, 166, 194). 0.90 EV restores the background without
# washing the already-aligned ground and subjects.
TEXTURED_SKY_EXPOSURE_BIAS = 0.90

BRIGHTNESS_NOTE = (
    "USD effective intensity is intensity * 2^exposure. Dome/sky EV is "
    "log2(effective/750) with Lift kloofendal 750 as IBL EV 0. Untextured dome "
    "color stays in the baked EXR. Untextured IBL EV is sky EV minus 0.10. "
    "Textured sky EV is intensity EV plus 0.90. "
    "Directional Sun intensity is effective/2000 so Cartpole 2000 stays 1.0. "
    "Brightness conversion has been applied, but has not been compared with "
    "Isaac Lab renders."
)

UNIFORM_COLOR_KEYS = {
    (0.75, 0.75, 0.75),
    (0.9, 0.9, 0.9),
    (1.0, 1.0, 1.0),
    (0.8, 0.8, 0.8),
    (0.75, 0.8, 1.0),
    (0.0, 0.0, 0.0),
}

TEXTURED_SKY_STEMS = (
    "kloofendal_43d_clear_puresky_4k",
    "abandoned_parking_4k",
    "evening_road_01_4k",
    "lakeside_4k",
    "autoshop_01_4k",
    "carpentry_shop_01_4k",
    "hospital_room_4k",
    "hotel_room_4k",
    "old_bus_depot_4k",
    "small_empty_house_4k",
    "surgery_4k",
    "photo_studio_01_4k",
)

SUN_ROLL_NOTE = (
    "Sun local +Y follows the USD DistantLight world direction. Roll around "
    "that axis keeps local +Z close to world +Z, or world +X when the light "
    "is nearly vertical."
)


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


def _luminance(color: tuple[float, float, float]) -> float:
    r, g, b = (float(color[0]), float(color[1]), float(color[2]))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def effective_intensity(intensity: float, exposure: float) -> float:
    return float(intensity) * (2.0 ** float(exposure))


def dome_exposure_ev(*, intensity: float, exposure: float, color: tuple[float, float, float], textured: bool) -> float:
    effective = effective_intensity(intensity, exposure)
    if textured:
        effective *= max(_luminance(color), 0.0)
    if effective <= 0.0:
        return -16.0
    return math.log2(effective / DOME_REFERENCE_INTENSITY)


def directional_sun_intensity(*, intensity: float, exposure: float) -> float:
    return effective_intensity(intensity, exposure) / DIRECTIONAL_INTENSITY_SCALE


def uniform_asset_stem(color: tuple[float, float, float]) -> str:
    rounded = _round_color(color)
    if rounded in UNIFORM_COLOR_KEYS:
        r, g, b = rounded
        return f"uniform_dome_r{int(round(r * 100.0)):03d}_g{int(round(g * 100.0)):03d}_b{int(round(b * 100.0)):03d}"
    r_i = int(round(float(color[0]) * 1000.0))
    g_i = int(round(float(color[1]) * 1000.0))
    b_i = int(round(float(color[2]) * 1000.0))
    return f"uniform_dome_r{r_i:04d}_g{g_i:04d}_b{b_i:04d}"


def uniform_products(color: tuple[float, float, float]) -> dict[str, str]:
    stem = uniform_asset_stem(color)
    prefix = f"assets/lightingpresets/{stem}"
    return {
        "skybox": f"{prefix}.exr.streamingimage",
        "diffuse": f"{prefix}_ibldiffuse.exr.streamingimage",
        "specular": f"{prefix}_iblspecular.exr.streamingimage",
        "stem": stem,
    }


def textured_products(stem: str) -> dict[str, str]:
    prefix = f"assets/lightingpresets/{stem}"
    return {
        "skybox": f"{prefix}.exr.streamingimage",
        "diffuse": f"{prefix}_ibldiffuse.exr.streamingimage",
        "specular": f"{prefix}_iblspecular.exr.streamingimage",
        "stem": stem,
    }


def match_textured_sky_stem(texture: str) -> str | None:
    lowered = texture.replace("\\", "/").lower()
    name = Path(lowered).name
    for stem in TEXTURED_SKY_STEMS:
        if stem in name or stem in lowered:
            return stem
    if KLOOFENDAL_TOKEN in lowered:
        return "kloofendal_43d_clear_puresky_4k"
    return None


def _normalize(vec: tuple[float, float, float]) -> tuple[float, float, float]:
    length = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])
    if length <= 1e-12:
        raise TaskLightingError(f"cannot normalize near-zero vector {vec!r}")
    return (vec[0] / length, vec[1] / length, vec[2] / length)


def _cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def sun_rotation_xyzw_from_direction(direction: tuple[float, float, float]) -> tuple[float, float, float, float]:
    """Quaternion xyzw whose local +Y equals ``direction``."""
    y_axis = _normalize(direction)
    helper = (1.0, 0.0, 0.0) if abs(_dot(y_axis, (0.0, 0.0, 1.0))) > 0.999 else (0.0, 0.0, 1.0)
    x_axis = _normalize(_cross(helper, y_axis))
    z_axis = _cross(x_axis, y_axis)
    # Rotation matrix columns are the world-space basis vectors.
    m00, m10, m20 = x_axis
    m01, m11, m21 = y_axis
    m02, m12, m22 = z_axis
    trace = m00 + m11 + m22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    quat = (x, y, z, w)
    norm = math.sqrt(sum(v * v for v in quat))
    return (quat[0] / norm, quat[1] / norm, quat[2] / norm, quat[3] / norm)


def _prim_world_direction_minus_z(prim: Any) -> tuple[float, float, float]:
    from pxr import Gf, UsdGeom

    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    direction = matrix.TransformDir(Gf.Vec3d(0.0, 0.0, -1.0))
    return _normalize((float(direction[0]), float(direction[1]), float(direction[2])))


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
        exposure_attr = prim.GetAttribute("inputs:exposure")
        intensity = float(intensity_attr.Get()) if intensity_attr and intensity_attr.HasAuthoredValue() else 1.0
        color = _as_rgb(color_attr.Get() if color_attr and color_attr.HasAuthoredValue() else None)
        exposure = float(exposure_attr.Get()) if exposure_attr and exposure_attr.HasAuthoredValue() else 0.0
        texture = ""
        if type_name == "DomeLight" and texture_attr and texture_attr.HasAuthoredValue():
            texture = _as_texture_path(texture_attr.Get())
        item: dict[str, Any] = {
            "path": str(prim.GetPath()),
            "type": type_name,
            "intensity": intensity,
            "exposure": exposure,
            "color": color,
            "texture_file": texture,
        }
        if type_name == "DistantLight":
            item["world_direction"] = _prim_world_direction_minus_z(prim)
        lights.append(item)
    return lights


def lights_fingerprint(lights: list[dict[str, Any]]) -> tuple[Any, ...]:
    rows = []
    for item in lights:
        direction = item.get("world_direction")
        rows.append(
            (
                item.get("path"),
                item.get("type"),
                round(float(item.get("intensity", 0.0)), 6),
                round(float(item.get("exposure", 0.0)), 6),
                tuple(round(float(c), 6) for c in item.get("color", (1.0, 1.0, 1.0))),
                str(item.get("texture_file") or ""),
                None if direction is None else tuple(round(float(c), 6) for c in direction),
            )
        )
    return tuple(rows)


def plan_o3de_lighting(lights: list[dict[str, Any]]) -> dict[str, Any]:
    """Plan O3DE sky, IBL and Sun from lights read off the current stage."""
    domes = [item for item in lights if item.get("type") == "DomeLight"]
    directionals = [item for item in lights if item.get("type") == "DistantLight"]
    if not domes and not directionals:
        raise TaskLightingError("USD stage has no DomeLight or DistantLight to align")
    if len(domes) > 1:
        raise TaskLightingError(f"multiple DomeLight prims are not supported: {[d['path'] for d in domes]}")
    if len(directionals) > 1:
        raise TaskLightingError(f"multiple DistantLight prims are not supported: {[d['path'] for d in directionals]}")

    dome = domes[0] if domes else None
    directional = directionals[0] if directionals else None
    texture = str((dome or {}).get("texture_file") or "")
    textured = bool(texture)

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
        "sun_set_rotation": False,
        "sun_rotation_xyzw": None,
        "sun_world_direction": None,
        "sun_roll_note": SUN_ROLL_NOTE,
        "isaac_directional_intensity": None,
        "isaac_directional_exposure": None,
        "isaac_dome_intensity": None,
        "isaac_dome_exposure": None,
        "dome_color": None,
        "use_sky_photo": False,
        "skybox": "",
        "diffuse": "",
        "specular": "",
        "fingerprint": lights_fingerprint(lights),
    }

    if dome is not None:
        plan["isaac_dome_intensity"] = float(dome["intensity"])
        plan["isaac_dome_exposure"] = float(dome.get("exposure", 0.0))
        plan["dome_color"] = tuple(float(x) for x in dome["color"])
        ev = dome_exposure_ev(
            intensity=float(dome["intensity"]),
            exposure=float(dome.get("exposure", 0.0)),
            color=tuple(float(x) for x in dome["color"]),
            textured=textured,
        )
        if textured:
            plan["sky_exposure"] = ev + TEXTURED_SKY_EXPOSURE_BIAS
            plan["ibl_exposure"] = ev
        else:
            plan["sky_exposure"] = ev
            plan["ibl_exposure"] = ev - UNTEXTURED_IBL_EXPOSURE_BIAS

    if directional is not None:
        direction = directional.get("world_direction") or (0.0, 0.0, -1.0)
        direction = tuple(float(x) for x in direction)
        plan["sun_enabled"] = True
        plan["sun_color"] = tuple(float(x) for x in directional["color"])
        plan["isaac_directional_intensity"] = float(directional["intensity"])
        plan["isaac_directional_exposure"] = float(directional.get("exposure", 0.0))
        plan["sun_intensity"] = directional_sun_intensity(
            intensity=float(directional["intensity"]),
            exposure=float(directional.get("exposure", 0.0)),
        )
        plan["sun_set_rotation"] = True
        plan["sun_world_direction"] = direction
        plan["sun_rotation_xyzw"] = sun_rotation_xyzw_from_direction(direction)

    if dome is not None and textured:
        stem = match_textured_sky_stem(texture)
        if stem is None:
            raise TaskLightingError(
                "textured DomeLight filename is not a mapped sky HDR; "
                f"refusing to keep a mismatched sky photo ({texture})"
            )
        if directional is not None:
            raise TaskLightingError("textured DomeLight tasks in this inventory have no DistantLight")
        products = textured_products(stem)
        plan["mode"] = "kloofendal_dome" if stem.startswith("kloofendal_") else "textured_dome"
        plan["use_sky_photo"] = True
        plan["skybox"] = products["skybox"]
        plan["diffuse"] = products["diffuse"]
        plan["specular"] = products["specular"]
        plan["sun_enabled"] = False
        plan["sun_intensity"] = 0.0
        plan["sun_set_rotation"] = False
        plan["sun_rotation_xyzw"] = None
        return plan

    if dome is not None:
        color = tuple(float(x) for x in dome["color"])
        products = uniform_products(color)
        plan["use_sky_photo"] = False
        plan["skybox"] = products["skybox"]
        plan["diffuse"] = products["diffuse"]
        plan["specular"] = products["specular"]
        plan["mode"] = "uniform_dome_and_directional" if directional is not None else "uniform_dome"
        if directional is None:
            plan["sun_enabled"] = False
            plan["sun_intensity"] = 0.0
            plan["sun_set_rotation"] = False
            plan["sun_rotation_xyzw"] = None
        return plan

    products = uniform_products((0.0, 0.0, 0.0))
    plan["mode"] = "directional_only"
    plan["use_sky_photo"] = False
    plan["skybox"] = products["skybox"]
    plan["diffuse"] = products["diffuse"]
    plan["specular"] = products["specular"]
    plan["sun_enabled"] = True
    return plan


def native_descriptor(plan: dict[str, Any]) -> str:
    rotation = plan.get("sun_rotation_xyzw")
    payload = {
        "skybox": plan["skybox"],
        "diffuse": plan["diffuse"],
        "specular": plan["specular"],
        "sky_exposure": float(plan["sky_exposure"]),
        "ibl_exposure": float(plan["ibl_exposure"]),
        "sun_enabled": bool(plan["sun_enabled"]),
        "sun_color": [float(x) for x in plan["sun_color"]],
        "sun_intensity": float(plan["sun_intensity"]),
        "sun_set_rotation": bool(plan.get("sun_set_rotation")),
        "mode": plan["mode"],
        "use_sky_photo": bool(plan["use_sky_photo"]),
    }
    if rotation is not None:
        payload["sun_rotation_xyzw"] = [float(x) for x in rotation]
    return json.dumps(payload, separators=(",", ":"))


def _project_paths() -> dict[str, Path]:
    from isaaclab_o3de.native import DEFAULT_PROJECT

    project = Path(DEFAULT_PROJECT)
    return {
        "project": project,
        "assets": project / "Assets" / "LightingPresets",
        "cache": project / "Cache" / "pc" / "assets" / "lightingpresets",
        "oiio": project / "build" / "windows" / "bin" / "profile" / "oiiotool.exe",
        "ap": project / "build" / "windows" / "bin" / "profile" / "AssetProcessorBatch.exe",
    }


def _cache_products_ready(stem: str) -> bool:
    cache = _project_paths()["cache"]
    needed = (
        cache / f"{stem}.exr.streamingimage",
        cache / f"{stem}_ibldiffuse.exr.streamingimage",
        cache / f"{stem}_iblspecular.exr.streamingimage",
    )
    return all(path.is_file() for path in needed)


def ensure_uniform_sky_products(color: tuple[float, float, float]) -> str:
    """Bake a uniform linear EXR and IBL products for ``color`` when missing."""
    stem = uniform_asset_stem(color)
    if _cache_products_ready(stem):
        return stem
    paths = _project_paths()
    assets = paths["assets"]
    assets.mkdir(parents=True, exist_ok=True)
    exr = assets / f"{stem}.exr"
    assetinfo = assets / f"{stem}.exr.assetinfo"
    template = assets / "uniform_dome_r075_g075_b075.exr.assetinfo"
    if not template.is_file():
        raise TaskLightingError(f"missing IBLSkybox assetinfo template: {template}")
    if not paths["oiio"].is_file():
        raise TaskLightingError(f"oiiotool is missing: {paths['oiio']}")
    r, g, b = (float(color[0]), float(color[1]), float(color[2]))
    if stem.startswith("uniform_dome_r") and _round_color(color) in UNIFORM_COLOR_KEYS:
        r, g, b = _round_color(color)
    cmd = [
        str(paths["oiio"]),
        "--pattern",
        f"constant:color={r},{g},{b}",
        "256x128",
        "3",
        "--chnames",
        "R,G,B",
        "-d",
        "half",
        "-o",
        str(exr),
    ]
    completed = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if completed.returncode != 0 or not exr.is_file():
        raise TaskLightingError(f"oiiotool failed to bake {stem}: {completed.stderr or completed.stdout}")
    shutil.copyfile(template, assetinfo)
    if not paths["ap"].is_file():
        raise TaskLightingError(f"AssetProcessorBatch is missing: {paths['ap']}")
    ap = subprocess.run(
        [str(paths["ap"]), f"--project-path={paths['project']}"],
        check=False,
        capture_output=True,
        text=True,
    )
    if not _cache_products_ready(stem):
        raise TaskLightingError(f"IBL products for {stem} were not produced; AssetProcessorBatch exit {ap.returncode}")
    return stem


def apply_stage_lighting(stage: Any, native: Any, *, ticks: int = 30, tick_fn=None) -> dict[str, Any]:
    """Read the current stage, apply the plan on NativeHost, and return readback."""
    lights = read_stage_lights(stage)
    plan = plan_o3de_lighting(lights)
    if plan["mode"] == "uniform_dome" or plan["mode"] == "uniform_dome_and_directional":
        color = tuple(float(x) for x in (plan.get("dome_color") or (0.75, 0.75, 0.75)))
        ensure_uniform_sky_products(color)
    elif plan["mode"] == "directional_only":
        ensure_uniform_sky_products((0.0, 0.0, 0.0))
    elif plan["mode"] in {"kloofendal_dome", "textured_dome"}:
        stem = Path(plan["skybox"]).name.replace(".exr.streamingimage", "")
        if not _cache_products_ready(stem):
            raise TaskLightingError(f"mapped sky products are missing for {stem}")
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
    return {
        "plan": plan,
        "readback": readback,
        "lights": lights,
        "fingerprint": plan["fingerprint"],
        "applied": True,
    }


def apply_stage_lighting_if_changed(
    stage: Any,
    native: Any,
    *,
    previous: dict[str, Any] | None,
    ticks: int = 30,
    tick_fn=None,
) -> dict[str, Any]:
    """Re-read stage lights and apply only when the fingerprint changed."""
    lights = read_stage_lights(stage)
    fingerprint = lights_fingerprint(lights)
    if previous is not None and previous.get("fingerprint") == fingerprint:
        held = dict(previous)
        held["applied"] = False
        held["lights"] = lights
        return held
    return apply_stage_lighting(stage, native, ticks=ticks, tick_fn=tick_fn)
