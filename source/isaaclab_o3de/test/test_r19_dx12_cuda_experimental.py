# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""R19 kitless tests for the non-default NVIDIA DX12-CUDA experimental switch.

These tests must not Create or Tick a Native Host, and must not start Atom,
Game, Kit, or Isaac Sim. They do not claim zero-copy delivery or close A.11.
"""

from __future__ import annotations

import ctypes

import pytest

from isaaclab_o3de.renderers import O3DERendererCfg
from isaaclab_o3de.renderers.dx12_cuda_import import (
    CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS,
    itemsize_for_format,
    typestr_for_format,
)

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_product_default_is_dx12_gpu_copy_with_synced_switch():
    cfg = O3DERendererCfg()
    assert cfg.frame_transport == "dx12_gpu_copy"
    assert cfg.experimental_nvidia_dx12_cuda is True


def test_rejects_zero_copy_transport():
    with pytest.raises(ValueError, match="frame_transport must be 'dx12_gpu_copy' or 'cpu_readback'"):
        O3DERendererCfg(frame_transport="zero_copy")


def test_force_cpu_readback_syncs_historical_switch_off():
    cfg = O3DERendererCfg(frame_transport="cpu_readback")
    assert cfg.frame_transport == "cpu_readback"
    assert cfg.experimental_nvidia_dx12_cuda is False


def test_itemsize_and_typestr_for_known_formats():
    assert itemsize_for_format("R8G8B8A8_UNORM") == 1
    assert itemsize_for_format("R8G8B8A8_UNORM_SRGB") == 1
    assert itemsize_for_format("R32_FLOAT") == 4
    assert itemsize_for_format("R32_UINT") == 4
    assert itemsize_for_format("R16G16B16A16_FLOAT") == 2
    assert typestr_for_format("R8G8B8A8_UNORM") == "|u1"
    assert typestr_for_format("R32_FLOAT") == "<f4"
    assert typestr_for_format("R32_UINT") == "<u4"
    assert typestr_for_format("R16G16B16A16_FLOAT") == "<f2"
    with pytest.raises(Exception, match="unsupported export format"):
        itemsize_for_format("BC3_UNORM")


def test_wait_params_matches_official_144_byte_layout():
    assert ctypes.sizeof(CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS) == 144
    assert CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS.flags.offset == 72
    wait = CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS()
    fence_value_offset = ctypes.addressof(wait.params.fence) - ctypes.addressof(wait)
    assert fence_value_offset == 0
    assert wait.flags == 0
    assert wait.params.fence.value == 0
    wait.params.fence.value = 1
    wait.flags = 0
    assert wait.params.fence.value == 1
    assert wait.flags == 0


def test_dx12_support_surface_covers_delivered_kinds():
    from isaaclab_o3de.renderers.o3de_renderer import experimental_dx12_cuda_unsupported_kinds

    assert experimental_dx12_cuda_unsupported_kinds(("rgb",)) == ()
    assert experimental_dx12_cuda_unsupported_kinds(("rgb", "motion_vectors")) == ()
    assert experimental_dx12_cuda_unsupported_kinds(("albedo", "normals", "rgb_hdr")) == ()


def test_force_cpu_cfg_is_explicit():
    cfg = O3DERendererCfg(frame_transport="cpu_readback")
    assert cfg.frame_transport == "cpu_readback"
    assert cfg.experimental_nvidia_dx12_cuda is False
