# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless PTC-54: include exported texture paths in the build_visual_payload material list.

No Host, no Create, no textureMap / useTexture binding. Cartpole (no texture keys)
must stay identical to the phase-1 payload snapshot taken before this change. A
mapping that declares a texture whose file is missing must fail instead of
emitting a color-only entry.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import pytest

from isaaclab_o3de.bridge.state_publisher import build_visual_payload
from isaaclab_o3de.native.provider import _visual
from isaaclab_o3de.scene_import import robot_mapping
from isaaclab_o3de.scene_import.native_material_payload import (
    ALLOWED_MATERIAL_KEYS,
    CARTPOLE_MAPPING,
    load_robot_mapping,
    material_map,
    materials_for_native_visual,
    materials_payload_for_visual,
    mesh_asset_map,
    validate_native_materials,
)

pytestmark = pytest.mark.kitless

PROJECT = robot_mapping.DEFAULT_O3DE_PROJECT_ROOT
MAPPINGS = PROJECT / "mappings_v2.7"
PHASE1_CARTPOLE_SHA256 = "410e32e9fb0596d098c24caa8c4aebfd0e1eb2e0e8165d53186a6a04887de03c"
PHASE1_CARTPOLE_CANONICAL = [
    {
        "materials": [
            {
                "base_color": [0.16705460740076816, 0.24128180873194083, 0.32992955922015454],
                "slot": "mesh",
            }
        ],
        "prim_path": "/cartpole/cart/visuals/mesh_0",
    },
    {
        "materials": [
            {
                "base_color": [0.0627848038945018, 0.0732482054967889, 0.15696043032643558],
                "slot": "mesh",
            }
        ],
        "prim_path": "/cartpole/pole/visuals/mesh_0",
    },
    {
        "materials": [
            {
                "base_color": [0.9199999570846558, 0.5899940657618288, 0.19999798536312596],
                "slot": "mesh",
            }
        ],
        "prim_path": "/cartpole/slider/visuals/mesh_0",
    },
]

PRODUCT_MAPPINGS = (
    "lift_franka.json",
    "rough_anymal.json",
    "shadow_hand_reorient.json",
)

MARBLE_PATH = "/World/ground/terrain/visualMaterial"


def _canonical_blob(rows: list[dict]) -> str:
    return json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _require_mapping(path: Path):
    if not path.is_file():
        pytest.skip(f"mapping is not at {path}")
    return load_robot_mapping(path)


def _payload_rows(mapping: robot_mapping.RobotMapping) -> list[dict]:
    rows = []
    assets = mesh_asset_map(mapping)
    materials = material_map(mapping)
    for visual in _iter_visuals(mapping):
        payload = build_visual_payload(visual, assets, materials, legacy_axis=False)
        via_helper = materials_payload_for_visual(mapping, visual)
        assert via_helper == payload["materials"]
        assert materials_for_native_visual(visual, assets, materials) == payload["materials"]
        rows.append({"prim_path": visual.prim_path, "materials": payload["materials"]})
    return rows


def _iter_visuals(mapping: robot_mapping.RobotMapping):
    for robot in mapping.robots:
        for link in robot.links:
            yield from link.visuals
    for obj in mapping.dynamic_objects:
        yield from obj.visuals
        for _env, visuals in obj.env_visuals:
            yield from visuals
    for obj in mapping.static_objects:
        yield from obj.visuals


def test_cartpole_payload_identical_to_phase1_snapshot():
    mapping = _require_mapping(CARTPOLE_MAPPING)
    rows = _payload_rows(mapping)
    blob = _canonical_blob(rows)
    assert hashlib.sha256(blob.encode("utf-8")).hexdigest() == PHASE1_CARTPOLE_SHA256
    assert rows == PHASE1_CARTPOLE_CANONICAL
    for row in rows:
        for entry in row["materials"]:
            assert "base_color_texture" not in entry
            assert "roughness_texture" not in entry
            assert "roughness" not in entry
            assert "metallic" not in entry
            assert set(entry) <= {"slot", "base_color"}


def test_materials_for_native_visual_still_has_no_second_algorithm():
    source = inspect.getsource(materials_for_native_visual)
    assert "build_visual_payload" in source
    assert "legacy_axis=False" in source
    assert "effective_base_color" not in source
    assert "base_color_texture" not in source
    assert "roughness_texture" not in source


def test_product_mappings_include_exported_texture_paths_and_keep_base_color():
    expected = {
        "lift_franka.json": {("/World/GroundPlane/Looks/theGrid", "base_color_texture"),
                             ("/World/GroundPlane/Looks/theGrid", "roughness_texture")},
        "rough_anymal.json": None,  # filled from mapping
        "shadow_hand_reorient.json": {("/DexCube/visuals/Looks/DexMaterial", "base_color_texture")},
    }
    seen_paths = set()
    for name in PRODUCT_MAPPINGS:
        mapping = _require_mapping(MAPPINGS / name)
        materials = material_map(mapping)
        authored_tex = {
            (mat.path, key)
            for mat in mapping.materials
            for key in robot_mapping.EXPORTED_TEXTURE_KEYS
            if getattr(mat, key) is not None
        }
        if name == "rough_anymal.json":
            assert MARBLE_PATH in materials
            marble = materials[MARBLE_PATH]
            assert marble.base_color_texture is None
            assert marble.roughness_texture is None
        if expected[name] is not None:
            assert authored_tex == expected[name]
        else:
            assert len(authored_tex) == 30
            assert all(key == "base_color_texture" for _path, key in authored_tex)
            assert (MARBLE_PATH, "base_color_texture") not in authored_tex

        payload_tex = set()
        for visual in _iter_visuals(mapping):
            payload = build_visual_payload(
                visual, mesh_asset_map(mapping), materials, legacy_axis=False
            )
            helper = materials_payload_for_visual(mapping, visual)
            assert helper == payload["materials"]
            for entry in payload["materials"]:
                material_path = (
                    visual.material
                    if entry["slot"] == robot_mapping.MESH_MATERIAL_SLOT
                    else dict(visual.subset_materials).get(entry["slot"][len(robot_mapping.SUBSET_SLOT_PREFIX) :])
                )
                if material_path is None:
                    continue
                material = materials[material_path]
                if material.effective_base_color is not None:
                    assert "base_color" in entry, "texture must not skip constant base_color"
                for key in robot_mapping.EXPORTED_TEXTURE_KEYS:
                    authored = getattr(material, key)
                    if authored is None:
                        assert key not in entry
                    else:
                        assert entry[key] == authored
                        resolved = robot_mapping.resolve_exported_texture_path(authored)
                        assert resolved.is_file()
                        seen_paths.add(resolved)
                        payload_tex.add((material.path, key))
        assert payload_tex == authored_tex
        for visual in _iter_visuals(mapping):
            validate_native_materials(materials_payload_for_visual(mapping, visual))

    assert len(seen_paths) == 17


def test_anymal_marble_has_no_exported_textures():
    mapping = _require_mapping(MAPPINGS / "rough_anymal.json")
    data = json.loads((MAPPINGS / "rough_anymal.json").read_text(encoding="utf-8"))
    raw = data["materials"][MARBLE_PATH]
    assert "TilesMarbleSpiderWhiteBrickBondHoned" in raw.get("mdl_sub_identifier", raw.get("source", ""))
    assert not any("texture" in key.lower() and isinstance(value, str) and value.endswith((".png", ".jpg", ".jpeg"))
                   for key, value in raw.items())
    material = material_map(mapping)[MARBLE_PATH]
    assert material.base_color_texture is None
    assert material.roughness_texture is None


def test_declared_texture_missing_file_fails_and_is_not_color_only():
    mapping = _require_mapping(MAPPINGS / "lift_franka.json")
    # Mutate the already-parsed MaterialSpec used by the payload builder.
    materials = dict(material_map(mapping))
    original = materials["/World/GroundPlane/Looks/theGrid"]
    missing = "assets/usdrouteb/lift_franka/textures/does_not_exist_ptc54.png"
    broken = robot_mapping.MaterialSpec(
        path=original.path,
        base_color=original.base_color,
        base_color_tint=original.base_color_tint,
        roughness=original.roughness,
        metallic=original.metallic,
        base_color_texture=missing,
        roughness_texture=original.roughness_texture,
    )
    materials[original.path] = broken
    visual = next(
        item
        for item in _iter_visuals(mapping)
        if item.material == original.path or original.path in dict(item.subset_materials).values()
    )
    with pytest.raises(robot_mapping.SceneError, match="does_not_exist_ptc54.png") as caught:
        build_visual_payload(visual, mesh_asset_map(mapping), materials, legacy_axis=False)
    message = str(caught.value)
    assert "declared texture" in message
    assert "does_not_exist_ptc54.png" in message
    # The same mapping with files present still produces textures, proving we did not drop them.
    good = build_visual_payload(visual, mesh_asset_map(mapping), material_map(mapping), legacy_axis=False)
    assert any("base_color_texture" in entry for entry in good["materials"])
    assert all("base_color" in entry for entry in good["materials"] if "base_color_texture" in entry)


def test_validate_native_materials_accepts_optional_texture_fields_and_rejects_unknown():
    assert "base_color_texture" in ALLOWED_MATERIAL_KEYS
    assert "roughness_texture" in ALLOWED_MATERIAL_KEYS
    assert "texture" not in ALLOWED_MATERIAL_KEYS
    cleaned = validate_native_materials(
        [
            {
                "slot": "mesh",
                "base_color": [0.1, 0.2, 0.3],
                "base_color_texture": "assets/usdrouteb/a.png",
                "roughness_texture": "assets/usdrouteb/b.png",
            }
        ]
    )
    assert cleaned[0]["base_color"] == [0.1, 0.2, 0.3]
    assert cleaned[0]["base_color_texture"] == "assets/usdrouteb/a.png"
    assert cleaned[0]["roughness_texture"] == "assets/usdrouteb/b.png"
    with pytest.raises(ValueError, match="only slot, base_color, roughness, metallic"):
        validate_native_materials([{"slot": "mesh", "texture": "x.png"}])
    with pytest.raises(ValueError, match="only slot, base_color, roughness, metallic"):
        validate_native_materials([{"slot": "mesh", "emissive": [1, 1, 1]}])
    with pytest.raises(ValueError, match="non-empty string"):
        validate_native_materials([{"slot": "mesh", "base_color_texture": ""}])


def test_provider_visual_accepts_optional_texture_fields():
    cleaned = _visual(
        {
            "product": "assets/usdrouteb/cartpole/meshes/b28e0f703779917b.glb.azmodel",
            "position": [0.0, 0.0, 0.0],
            "quaternion": [0.0, 0.0, 0.0, 1.0],
            "scale": [1.0, 1.0, 1.0],
            "materials": [
                {
                    "slot": "mesh",
                    "base_color": [0.2, 0.2, 0.2],
                    "base_color_texture": "assets/usdrouteb/lift_franka/textures/default_ground_plane_albedo.png",
                }
            ],
        }
    )
    assert cleaned["materials"][0]["base_color_texture"].endswith("default_ground_plane_albedo.png")
    assert cleaned["materials"][0]["base_color"] == [0.2, 0.2, 0.2]


def test_nativehost_parse_accepts_optional_texture_fields_without_binding():
    candidates = [
        Path(r"C:\Users\cloud.jin\Workspace\o3de\Gems\IsaacLabBridge\Code\Source\Host\NativeHost.cpp"),
        Path(r"C:\Users\cloud.jin\Workspace\o3de\Gems\IsaacLabBridge\Code\Include\IsaacLabBridge\RobotStateMapper.h"),
    ]
    cpp = candidates[0]
    header = candidates[1]
    if not cpp.is_file() or not header.is_file():
        pytest.skip("NativeHost.cpp / RobotStateMapper.h not available")
    source = cpp.read_text(encoding="utf-8")
    region = source.split("bool ParseMaterialOverrides(", 1)[1].split("bool SafeProduct(", 1)[0]
    assert '"base_color_texture"' in region
    assert '"roughness_texture"' in region
    assert '{ "slot", "base_color", "roughness", "metallic", "base_color_texture", "roughness_texture" }' in region
    assert "textureMap" not in region
    assert "useTexture" not in region
    # Application code must not start binding these fields in this ticket.
    apply_region = source
    if "bool NativeHost::ApplyMappedMaterials(" in source:
        apply_region = source.split("bool NativeHost::ApplyMappedMaterials(", 1)[1]
        # stop at a later method if present
        for stop in ("bool NativeHost::GetMappedScene", "bool NativeHost::ClearMappedScene", "void NativeHost::"):
            if stop in apply_region:
                apply_region = apply_region.split(stop, 1)[0]
                break
    assert "textureMap" not in apply_region
    assert "useTexture" not in apply_region
    header_text = header.read_text(encoding="utf-8")
    assert "baseColorTexture" in header_text
    assert "roughnessTexture" in header_text
    assert "textureMap" not in header_text
    assert "useTexture" not in header_text
