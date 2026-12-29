# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Kitless PTC-74: frozen API and fail-closed contracts without Host."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_frozen_api_name_present_in_native_python_and_product():
    nh_py = Path(r"C:\Users\cloud.jin\Workspace\o3de\Gems\IsaacLabBridge\Code\Source\Host\NativeHostPython.cpp")
    nh_cpp = Path(r"C:\Users\cloud.jin\Workspace\o3de\Gems\IsaacLabBridge\Code\Source\Host\NativeHost.cpp")
    nh_h = Path(r"C:\Users\cloud.jin\Workspace\o3de\Gems\IsaacLabBridge\Code\Source\Host\NativeHost.h")
    nc = Path(r"C:\Users\cloud.jin\Workspace\IsaacLab\source\isaaclab_o3de\isaaclab_o3de\native_context.py")
    rr = Path(r"C:\Users\cloud.jin\Workspace\IsaacLab\source\isaaclab_o3de\isaaclab_o3de\renderers\o3de_renderer.py")
    for p in (nh_py, nc, rr):
        assert "upload_and_bind_mapped_material_texture" in p.read_text(encoding="utf-8")
    cpp = nh_cpp.read_text(encoding="utf-8")
    hdr = nh_h.read_text(encoding="utf-8")
    assert "UploadAndBindMappedMaterialTexture" in cpp
    assert "UploadAndBindMappedMaterialTexture" in hdr
    assert 'textureSlot == "base_color"' in cpp
    assert 'textureSlot == "roughness"' in cpp
    assert "TransformColor" in cpp
    assert "LinearSRGB" in cpp
    assert "ACEScg" in cpp
    region_start = cpp.find("bool NativeHost::SetMappedMaterialProperties")
    region_end = cpp.find("bool NativeHost::UploadAndBindMappedMaterialTexture")
    region = cpp[region_start:region_end]
    assert "upload_and_bind" not in region
    assert "CreateFromCpuData" in cpp


def test_native_context_fail_closed_when_not_open():
    from isaaclab_o3de.native_context import O3DENativeContext

    ctx = O3DENativeContext.__new__(O3DENativeContext)
    ctx._fail = O3DENativeContext._fail.__get__(ctx, O3DENativeContext)
    ctx.is_open = lambda: False  # type: ignore[method-assign]
    ctx.native_module = lambda: SimpleNamespace()  # type: ignore[method-assign]
    with pytest.raises(Exception):
        ctx.upload_and_bind_mapped_material_texture(
            path="x", visual_index=0, slot="mesh", texture_slot="base_color", pixels=np.zeros((4, 4, 3), np.uint8)
        )
