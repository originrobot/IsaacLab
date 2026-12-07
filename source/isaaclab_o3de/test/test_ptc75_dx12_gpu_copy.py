# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""PTC-75 kitless descriptor / support-surface checks for DX12 GPU copy path.

Must not Create or Tick a Native Host. Does not claim zero-copy or close A.11.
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
from isaaclab_o3de.renderers.o3de_renderer import (
    _EXPERIMENTAL_DX12_CUDA_DEVICE_KINDS,
    _EXPERIMENTAL_DX12_CUDA_FAIL_CLOSED_KINDS,
    _SUPPORTED_KIND_NAMES,
    experimental_dx12_cuda_unsupported_kinds,
)

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_switch_defaults_and_transport_contract():
    cfg = O3DERendererCfg()
    assert cfg.frame_transport == "dx12_gpu_copy"
    assert cfg.experimental_nvidia_dx12_cuda is True
    forced = O3DERendererCfg(frame_transport="cpu_readback")
    assert forced.frame_transport == "cpu_readback"
    assert forced.experimental_nvidia_dx12_cuda is False
    with pytest.raises(ValueError, match="frame_transport must be 'dx12_gpu_copy' or 'cpu_readback'"):
        O3DERendererCfg(frame_transport="zero_copy")


def test_support_surface_partition_covers_delivered_kinds():
    delivered = set(_SUPPORTED_KIND_NAMES)
    device = set(_EXPERIMENTAL_DX12_CUDA_DEVICE_KINDS)
    refused = set(_EXPERIMENTAL_DX12_CUDA_FAIL_CLOSED_KINDS)
    assert device.isdisjoint(refused)
    assert device | refused == delivered


def test_unsupported_kinds_helper():
    assert experimental_dx12_cuda_unsupported_kinds(("rgb", "depth")) == ()
    assert experimental_dx12_cuda_unsupported_kinds(("rgba", "distance_to_camera")) == ()
    assert experimental_dx12_cuda_unsupported_kinds(("rgb", "motion_vectors", "albedo")) == ()
    assert experimental_dx12_cuda_unsupported_kinds(("normals", "rgb_hdr")) == ()


def test_format_itemsize_typestr_value_domain():
    assert itemsize_for_format("R8G8B8A8_UNORM") == 1
    assert typestr_for_format("R8G8B8A8_UNORM") == "|u1"
    assert itemsize_for_format("R32_FLOAT") == 4
    assert typestr_for_format("R32_FLOAT") == "<f4"
    assert itemsize_for_format("R32_UINT") == 4
    assert typestr_for_format("R32_UINT") == "<u4"
    assert itemsize_for_format("R16G16B16A16_FLOAT") == 2
    assert typestr_for_format("R16G16B16A16_FLOAT") == "<f2"
    assert itemsize_for_format("R16G16_FLOAT") == 2
    assert typestr_for_format("R16G16_FLOAT") == "<f2"
    assert itemsize_for_format("R10G10B10A2_UNORM") == 4
    assert typestr_for_format("R10G10B10A2_UNORM") == "<u4"


def test_cuda_wait_params_layout_domain():
    assert ctypes.sizeof(CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS) == 144
    assert CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS.flags.offset == 72


def test_offscreen_pipeline_template_defaults_to_isaaclab_offscreen_rt():
    cfg = O3DERendererCfg()
    assert cfg.offscreen_pipeline_template == "IsaacLabOffscreenRT"
