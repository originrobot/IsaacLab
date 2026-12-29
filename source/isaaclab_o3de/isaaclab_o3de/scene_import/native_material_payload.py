# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Native LoadMappedScene material payload helpers.

This module does not invent a second color algorithm. Slot expansion, tint
premultiplication and clamp come only from
:func:`~isaaclab_o3de.bridge.state_publisher.build_visual_payload`, which
calls :meth:`~isaaclab_o3de.scene_import.robot_mapping.MaterialSpec.effective_base_color`.

Cartpole's three OmniPBR materials declare ``base_color`` / ``base_color_tint``
only. The payload therefore omits ``roughness`` and ``metallic``. Native must
not write those channels; if a later read-back sees asset defaults, the
allowed StandardPBR type defaults are ``roughness.factor=1.0`` and
``metallic.factor=0.0``. Do not rewrite them to 0.5 to imitate OmniPBR.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from isaaclab_o3de.bridge.state_publisher import build_visual_payload
from isaaclab_o3de.scene_import import robot_mapping

ALLOWED_MATERIAL_KEYS = frozenset(
    {
        "slot",
        "base_color",
        "roughness",
        "metallic",
        "base_color_texture",
        "roughness_texture",
        "uv_scale",
    }
)
CARTPOLE_MAPPING = Path(
    r"C:\Users\cloud.jin\Workspace\IsaacLabO3DEProject-ptc17\mappings_v2.7\cartpole.json"
)


def mesh_asset_map(mapping: robot_mapping.RobotMapping) -> dict[str, robot_mapping.MeshAssetSpec]:
    return {asset.mesh_asset_id: asset for asset in mapping.mesh_assets}


def material_map(mapping: robot_mapping.RobotMapping) -> dict[str, robot_mapping.MaterialSpec]:
    return {material.path: material for material in mapping.materials}


def materials_for_native_visual(
    visual: robot_mapping.VisualSpec,
    mesh_assets: dict[str, robot_mapping.MeshAssetSpec],
    materials: dict[str, robot_mapping.MaterialSpec],
) -> list[dict]:
    """Return the Native ``materials`` list for one visual.

    The return value is exactly ``build_visual_payload(...)["materials"]`` with
    ``legacy_axis=False``. Do not reimplement tint or clamp here.
    """
    return build_visual_payload(visual, mesh_assets, materials, legacy_axis=False)["materials"]


def load_robot_mapping(path: str | Path) -> robot_mapping.RobotMapping:
    """Load a mapping file, accepting a UTF-8 BOM if the kit wrote one."""
    raw = Path(path).read_text(encoding="utf-8-sig")
    import json

    data = json.loads(raw)
    if not isinstance(data, dict):
        raise robot_mapping.SceneError(f"{path}: mapping file must contain a JSON object.")
    try:
        return robot_mapping.parse(data)
    except robot_mapping.SceneError as error:
        raise robot_mapping.SceneError(f"{path}: {error}") from error


def iter_visual_specs(mapping: robot_mapping.RobotMapping) -> Iterable[robot_mapping.VisualSpec]:
    for robot in mapping.robots:
        for link in robot.links:
            yield from link.visuals
    for obj in mapping.dynamic_objects:
        yield from obj.visuals
        for _env, visuals in obj.env_visuals:
            yield from visuals
    for obj in mapping.static_objects:
        yield from obj.visuals


def visual_declares_color(
    visual: robot_mapping.VisualSpec, materials: Mapping[str, robot_mapping.MaterialSpec]
) -> bool:
    paths: list[str] = []
    if visual.material:
        paths.append(visual.material)
    paths.extend(path for _subset, path in visual.subset_materials)
    return any(
        path in materials and materials[path].effective_base_color is not None for path in paths
    )


def require_materials_if_color_declared(
    visual: robot_mapping.VisualSpec,
    materials: Mapping[str, robot_mapping.MaterialSpec],
    payload_materials: Sequence[Mapping[str, Any]],
) -> list[dict]:
    """Fail-closed when the mapping declared a color but the payload is empty."""
    listed = [dict(entry) for entry in payload_materials]
    if visual_declares_color(visual, materials) and not any("base_color" in entry for entry in listed):
        raise ValueError(
            "mapping declared a color but produced empty materials; refusing a colorless descriptor"
        )
    return listed


def materials_payload_for_visual(mapping: robot_mapping.RobotMapping, visual: robot_mapping.VisualSpec) -> list[dict]:
    assets = mesh_asset_map(mapping)
    materials = material_map(mapping)
    payload = materials_for_native_visual(visual, assets, materials)
    return require_materials_if_color_declared(visual, materials, payload)


def _finite_unit_scalar(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    number = float(value)
    if not math.isfinite(number) or number < 0.0 or number > 1.0:
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    return number


def _finite_unit_rgb(value: Any, name: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} must contain 3 finite numbers in [0, 1]")
    return [_finite_unit_scalar(component, name) for component in value]


def validate_native_materials(value: Any) -> list[dict]:
    """Validate an optional Native ``materials`` list (OnlyMembers + [0, 1] / finite).

    An omitted field is handled by the caller. An empty list is valid and means
    "write no override for this visual."
    """
    if not isinstance(value, list):
        raise ValueError("materials must be a list")
    seen_slots: set[str] = set()
    out: list[dict] = []
    for entry in value:
        if not isinstance(entry, dict) or entry.keys() - ALLOWED_MATERIAL_KEYS:
            raise ValueError(
                "materials entry must contain only slot, base_color, roughness, metallic, "
                "base_color_texture, roughness_texture, uv_scale"
            )
        slot = entry.get("slot")
        if not isinstance(slot, str) or not slot:
            raise ValueError("materials entry requires a non-empty slot")
        if slot in seen_slots:
            raise ValueError(f"duplicate materials slot: {slot}")
        seen_slots.add(slot)
        cleaned: dict[str, Any] = {"slot": slot}
        if "base_color" in entry:
            cleaned["base_color"] = _finite_unit_rgb(entry["base_color"], "base_color")
        if "roughness" in entry:
            cleaned["roughness"] = _finite_unit_scalar(entry["roughness"], "roughness")
        if "metallic" in entry:
            cleaned["metallic"] = _finite_unit_scalar(entry["metallic"], "metallic")
        for texture_key in ("base_color_texture", "roughness_texture"):
            if texture_key in entry:
                value = entry[texture_key]
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{texture_key} must be a non-empty string")
                cleaned[texture_key] = value
        if "uv_scale" in entry:
            uv_scale = entry["uv_scale"]
            if (
                not isinstance(uv_scale, (list, tuple))
                or len(uv_scale) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in uv_scale)
            ):
                raise ValueError("materials entry uv_scale must be a length-2 numeric array")
            if any(not math.isfinite(float(v)) for v in uv_scale):
                raise ValueError("materials entry uv_scale values must be finite")
            cleaned["uv_scale"] = [float(uv_scale[0]), float(uv_scale[1])]
        out.append(cleaned)
    return out


def specs_for_identities(
    mapping: robot_mapping.RobotMapping, identities: Iterable[str]
) -> list[robot_mapping.VisualSpec]:
    identity_set = {item for item in identities if item}
    return [visual for visual in iter_visual_specs(mapping) if visual.prim_path in identity_set]


def unique_materials_for_identities(
    mapping: robot_mapping.RobotMapping, identities: Iterable[str]
) -> list[dict] | None:
    """Return the unique materials payload for prim identities, or None if none match.

    Distinct payloads for one prim, or a declared color that yields an empty
    list, fail closed.
    """
    specs = specs_for_identities(mapping, identities)
    if not specs:
        return None
    payloads = [materials_payload_for_visual(mapping, spec) for spec in specs]
    first = payloads[0]
    for other in payloads[1:]:
        if other != first:
            raise ValueError(
                "one prim maps to multiple material payloads that are not identical; fail-closed"
            )
    return first


def require_aligned_materials(
    mapping: robot_mapping.RobotMapping, identities: Iterable[str], *, context: str
) -> list[dict]:
    payload = unique_materials_for_identities(mapping, identities)
    if payload is None:
        raise ValueError(f"{context}: could not uniquely align a mapping visual for materials")
    return payload


def maybe_parse_mapping(mapping: Any) -> robot_mapping.RobotMapping | None:
    if isinstance(mapping, robot_mapping.RobotMapping):
        return mapping
    if not isinstance(mapping, dict):
        return None
    if mapping.get("mapping_version") != 2 or "mesh_assets" not in mapping or "materials" not in mapping:
        return None
    return robot_mapping.parse(mapping)


def parse_or_reject_full_mapping(mapping: Any, *, context: str) -> robot_mapping.RobotMapping:
    parsed = maybe_parse_mapping(mapping)
    if parsed is None:
        raise ValueError(f"{context}: expected a schema v2 RobotMapping with mesh_assets and materials")
    return parsed
