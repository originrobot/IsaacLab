# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless PTC-56: GetMappedMaterials minimal extension reads textureMap/useTexture.

No Host, no Create, no property read-back in this file. These tests only assert
the C++ source contract. They do not claim textures are bound, Host accepted,
or material phase 2 is complete.
"""

from __future__ import annotations

from pathlib import Path

import pytest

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


def test_get_mapped_materials_reads_texturemap_and_usetexture_when_requested():
    source = _native_host_cpp().read_text(encoding="utf-8")
    body = _function(source, "bool NativeHost::GetMappedMaterials(", "bool NativeHost::GetSegmentationIdTable(")
    assert "BaseColorTextureMapProperty" in body
    assert "BaseColorUseTextureProperty" in body
    assert "RoughnessTextureMapProperty" in body
    assert "RoughnessUseTextureProperty" in body
    assert "GetAssetPathById" in body
    assert "baseTexRequested" in body
    assert "roughTexRequested" in body
    # Fail-closed on a requested texture that cannot be read; do not return color-only success.
    assert "requested baseColor.textureMap" in body
    assert "requested baseColor.useTexture" in body
    assert "requested roughness.textureMap" in body
    assert "requested roughness.useTexture" in body
    assert body.find("requested baseColor.textureMap") < body.find("writeTextureMap")
    # Still reads constant color; does not skip it when a texture is requested.
    assert "BaseColorProperty" in body
    assert "baseRequested" in body
    for forbidden in (
        "normal.textureMap",
        "clearCoat.textureMap",
        "clearcoat.textureMap",
        "opacity.textureMap",
        "TryApplyMaterials(",
        "IsaacLabBridgeSystemComponent",
    ):
        assert forbidden not in body, forbidden


def test_get_mapped_materials_requested_any_includes_texture_flags():
    source = _native_host_cpp().read_text(encoding="utf-8")
    body = _function(source, "bool NativeHost::GetMappedMaterials(", "bool NativeHost::GetSegmentationIdTable(")
    assert "hasBaseColorTexture" in body
    assert "hasRoughnessTexture" in body
