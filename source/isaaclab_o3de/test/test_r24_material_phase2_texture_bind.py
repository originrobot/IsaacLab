# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless PTC-55: LoadMappedScene binds payload textures to textureMap and useTexture.

No Host, no Create, no property read-back, no Atom/Game/Kit/Isaac Sim. These tests
assert the ApplyMappedMaterials write path and fail-closed contracts in source,
plus cartpole payload identity with material phase 1. They do not claim Host
acceptance or that material phase 2 is complete.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from isaaclab_o3de.bridge.state_publisher import build_visual_payload
from isaaclab_o3de.scene_import import robot_mapping
from isaaclab_o3de.scene_import.native_material_payload import (
    CARTPOLE_MAPPING,
    load_robot_mapping,
    material_map,
    materials_for_native_visual,
    materials_payload_for_visual,
    mesh_asset_map,
)

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def _native_host_cpp() -> Path:
    candidates = [
        Path(r"C:\Users\cloud.jin\Workspace\o3de\Gems\IsaacLabBridge\Code\Source\Host\NativeHost.cpp"),
    ]
    try:
        from isaaclab_o3de.native import DEFAULT_ENGINE

        candidates.insert(0, Path(DEFAULT_ENGINE) / "Gems/IsaacLabBridge/Code/Source/Host/NativeHost.cpp")
    except Exception:
        pass
    for path in candidates:
        if path.is_file():
            return path
    pytest.skip("NativeHost.cpp not available for the source contract")


def _function(source: str, signature: str, *stop_at: str) -> str:
    start = source.find(signature)
    if start < 0:
        raise AssertionError(f"missing {signature}")
    rest = source[start:]
    end = len(rest)
    for stop in stop_at:
        idx = rest.find(stop, len(signature))
        if idx != -1:
            end = min(end, idx)
    return rest[:end]


def _apply_and_helpers(source: str) -> str:
    start = source.find("constexpr const char* BaseColorProperty = \"baseColor.color\";")
    if start < 0:
        raise AssertionError("missing BaseColorProperty constants")
    apply = source.find("bool NativeHost::ApplyMappedMaterials(")
    if apply < 0:
        raise AssertionError("missing ApplyMappedMaterials")
    stop = source.find("bool NativeHost::GetMappedScene(", apply)
    if stop < 0:
        raise AssertionError("missing GetMappedScene after ApplyMappedMaterials")
    return source[start:stop]


def test_property_names_and_constant_then_texture_write_order():
    source = _native_host_cpp().read_text(encoding="utf-8")
    region = _apply_and_helpers(source)
    apply_fn = _function(source, "bool NativeHost::ApplyMappedMaterials(", "bool NativeHost::GetMappedScene(")
    assert 'constexpr const char* BaseColorProperty = "baseColor.color";' in region
    assert 'constexpr const char* RoughnessProperty = "roughness.factor";' in region
    assert 'constexpr const char* MetallicProperty = "metallic.factor";' in region
    assert 'constexpr const char* BaseColorTextureMapProperty = "baseColor.textureMap";' in region
    assert 'constexpr const char* BaseColorUseTextureProperty = "baseColor.useTexture";' in region
    assert 'constexpr const char* RoughnessTextureMapProperty = "roughness.textureMap";' in region
    assert 'constexpr const char* RoughnessUseTextureProperty = "roughness.useTexture";' in region
    # Constants first, then textureMap, then useTexture. Do not skip base color.
    assert apply_fn.find("if (material.hasBaseColor)") < apply_fn.find("if (material.hasBaseColorTexture)")
    assert apply_fn.find("if (material.hasRoughness)") < apply_fn.find("if (material.hasRoughnessTexture)")
    assert apply_fn.find("if (material.hasMetallic)") < apply_fn.find("if (material.hasBaseColorTexture)")
    bind_fn = _function(source, "bool BindMappedTexture(", "bool PropertyIsOverridden(")
    assert bind_fn.find("textureMapProperty") < bind_fn.find("useTextureProperty")
    assert "SetMaterialPropertyValue(entityId, slotId, textureMapProperty" in bind_fn
    assert "SetMaterialPropertyValue(entityId, slotId, useTextureProperty" in bind_fn
    assert bind_fn.find("SetMaterialPropertyValue(entityId, slotId, textureMapProperty") < bind_fn.find(
        "SetMaterialPropertyValue(entityId, slotId, useTextureProperty"
    )
    # Still write the constant even when a texture is present.
    assert "do not silently drop the" in apply_fn
    assert "constant write" in apply_fn
    assert "if (material.hasBaseColorTexture)" in apply_fn
    assert "if (material.hasRoughnessTexture)" in apply_fn


def test_bind_does_not_expand_to_normal_clearcoat_or_opacity():
    source = _native_host_cpp().read_text(encoding="utf-8")
    region = _apply_and_helpers(source)
    for forbidden in (
        "normal.textureMap",
        "normal.useTexture",
        "clearCoat.textureMap",
        "clearCoat.useTexture",
        "clearcoat.textureMap",
        "opacity.textureMap",
        "opacity.useTexture",
        "specular.textureMap",
        "emissive.textureMap",
    ):
        assert forbidden not in region, forbidden


def test_missing_file_and_catalog_miss_fail_closed_and_are_distinct():
    source = _native_host_cpp().read_text(encoding="utf-8")
    bind_fn = _function(source, "bool BindMappedTexture(", "bool PropertyIsOverridden(")
    apply_fn = _function(source, "bool NativeHost::ApplyMappedMaterials(", "bool NativeHost::GetMappedScene(")
    assert "Declared mapped texture is not on disk:" in bind_fn
    assert "Mapped texture product was not found in the catalog:" in bind_fn
    assert "AZ::IO::SystemFile::Exists" in bind_fn
    assert "GetAssetIdByPath" in bind_fn
    assert "StreamingImageAsset::RTTI_Type()" in bind_fn
    assert "if (!assetId.IsValid())" in bind_fn
    assert "return false;" in bind_fn
    # File check happens before catalog lookup.
    assert bind_fn.find("Declared mapped texture is not on disk:") < bind_fn.find(
        "Mapped texture product was not found in the catalog:"
    )
    assert bind_fn.find("SystemFile::Exists") < bind_fn.find("GetAssetIdByPath")
    # Apply must fail the load when either bind returns false; no color-only success path.
    assert "if (!BindMappedTexture(" in apply_fn
    assert apply_fn.count("if (!BindMappedTexture(") == 2
    # Both call sites return false.
    after_first = apply_fn.split("if (!BindMappedTexture(", 1)[1]
    assert "return false;" in after_first.split("if (!BindMappedTexture(", 1)[0]
    after_second = apply_fn.split("if (!BindMappedTexture(", 2)[2]
    assert "return false;" in after_second
    # Do not call the TCP soft-fail applier; do not activate the system component here.
    assert "TryApplyMaterials(" not in apply_fn
    assert "TryApplyMaterials(" not in bind_fn
    assert "IsaacLabBridgeSystemComponent" not in apply_fn
    assert "IsaacLabBridgeSystemComponent" not in bind_fn


# Same phase-1 snapshot as test_r23 / PTC-54. Do not invent a second digest.
PHASE1_CARTPOLE_SHA256 = "410e32e9fb0596d098c24caa8c4aebfd0e1eb2e0e8165d53186a6a04887de03c"


def _payload_rows(mapping: robot_mapping.RobotMapping) -> list[dict]:
    rows = []
    assets = mesh_asset_map(mapping)
    materials = material_map(mapping)
    visuals = []
    for robot in mapping.robots:
        for link in robot.links:
            visuals.extend(link.visuals)
    for obj in mapping.dynamic_objects:
        visuals.extend(obj.visuals)
        for _env, env_visuals in obj.env_visuals:
            visuals.extend(env_visuals)
    for obj in mapping.static_objects:
        visuals.extend(obj.visuals)
    for visual in visuals:
        payload = build_visual_payload(visual, assets, materials, legacy_axis=False)
        assert materials_payload_for_visual(mapping, visual) == payload["materials"]
        assert materials_for_native_visual(visual, assets, materials) == payload["materials"]
        rows.append({"prim_path": visual.prim_path, "materials": payload["materials"]})
    return rows


def test_cartpole_phase1_payload_unchanged_and_has_no_texture_writes():
    if not CARTPOLE_MAPPING.is_file():
        pytest.skip(f"cartpole mapping is not at {CARTPOLE_MAPPING}")
    mapping = load_robot_mapping(CARTPOLE_MAPPING)
    rows = _payload_rows(mapping)
    blob = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(blob.encode("utf-8")).hexdigest() == PHASE1_CARTPOLE_SHA256
    for row in rows:
        for entry in row["materials"]:
            assert "base_color_texture" not in entry
            assert "roughness_texture" not in entry
            assert "roughness" not in entry
            assert "metallic" not in entry
            assert "base_color" in entry
            assert set(entry) <= {"slot", "base_color"}
    source = _native_host_cpp().read_text(encoding="utf-8")
    apply_fn = _function(source, "bool NativeHost::ApplyMappedMaterials(", "bool NativeHost::GetMappedScene(")
    # Texture writes are gated on has*Texture; cartpole payloads never set those flags.
    assert "if (material.hasBaseColorTexture)" in apply_fn
    assert "if (material.hasRoughnessTexture)" in apply_fn
    # Empty materials lists still skip the per-slot write loop.
    assert "if (visual.materials.empty())" in apply_fn


def test_parsed_override_struct_still_carries_texture_paths():
    header = Path(r"C:\Users\cloud.jin\Workspace\o3de\Gems\IsaacLabBridge\Code\Include\IsaacLabBridge\RobotStateMapper.h")
    if not header.is_file():
        header = _native_host_cpp().parents[3] / "Include" / "IsaacLabBridge" / "RobotStateMapper.h"
    if not header.is_file():
        pytest.skip("RobotStateMapper.h not available")
    text = header.read_text(encoding="utf-8")
    region = text.split("struct MaterialOverrideSpec", 1)[1].split("struct ", 1)[0]
    assert "bool hasBaseColorTexture = false;" in region
    assert "AZStd::string baseColorTexture;" in region
    assert "bool hasRoughnessTexture = false;" in region
    assert "AZStd::string roughnessTexture;" in region
    # useTexture is a write-time flag, not a parsed payload field.
    assert "useTexture" not in region
    assert "textureMap" not in region
    source = _native_host_cpp().read_text(encoding="utf-8")
    parse = _function(source, "bool ParseMaterialOverrides(", "bool SafeProduct(", "bool ParseNativeScene(")
    assert "override.hasBaseColorTexture" in parse
    assert "override.baseColorTexture" in parse
    assert "override.hasRoughnessTexture" in parse
    assert "override.roughnessTexture" in parse
