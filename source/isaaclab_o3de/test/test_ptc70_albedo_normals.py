# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""PTC-70 kitless tests for albedo / normals unpack helpers (no real Host)."""
from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from isaaclab.renderers.output_contract import RenderBufferKind
from isaaclab.sensors.camera.camera_cfg import CameraCfg, PinholeCameraCfg

from isaaclab_o3de.renderers.o3de_renderer import (
    O3DERendererError,
    decode_normal_signed_octahedron,
    is_albedo_r8g8b8a8_unorm,
    is_normals_r10g10b10a2_unorm,
    unpack_albedo_r8g8b8a8,
    unpack_normals_r10g10b10a2,
)
from isaaclab_o3de.renderers.o3de_renderer_cfg import O3DERendererCfg


def test_unpack_albedo_r8g8b8a8() -> None:
    width, height = 2, 2
    src = np.arange(width * height * 4, dtype=np.uint8).reshape(height, width, 4)
    out = unpack_albedo_r8g8b8a8(src.tobytes(), width, height)
    assert out.shape == (height, width, 4)
    assert out.dtype == np.uint8
    assert np.array_equal(out, src)


def test_octahedron_roundtrip_axis() -> None:
    # EncodeNormalSignedOctahedron for +Z ~ (0.5,0.5,1) after encode path for (0,0,1):
    # normal/(abs sum)=(0,0,1); y=0.5; x=0.5; y=0.5; z=1
    enc = np.array([[[0.5, 0.5, 1.0]]], dtype=np.float32)
    n = decode_normal_signed_octahedron(enc)
    assert n.shape == (1, 1, 3)
    assert float(n[0, 0, 2]) == pytest.approx(1.0, abs=1e-5)
    assert abs(float(n[0, 0, 0])) < 1e-5
    assert abs(float(n[0, 0, 1])) < 1e-5


def test_unpack_normals_packed_uint32() -> None:
    width, height = 1, 1
    # R=512, G=512, B=1023, A=0 -> approx encode of +Z
    word = np.uint32((512) | (512 << 10) | (1023 << 20))
    raw = np.array([word], dtype="<u4").tobytes()
    out = unpack_normals_r10g10b10a2(raw, width, height)
    assert out.shape == (1, 1, 3)
    assert out.dtype == np.float32
    assert float(out[0, 0, 2]) == pytest.approx(1.0, abs=1e-3)


def test_format_tokens() -> None:
    assert is_albedo_r8g8b8a8_unorm("R8G8B8A8_UNORM")
    assert not is_albedo_r8g8b8a8_unorm("R10G10B10A2_UNORM")
    assert is_normals_r10g10b10a2_unorm("R10G10B10A2_UNORM")
    assert not is_normals_r10g10b10a2_unorm("R16G16_FLOAT")


def test_albedo_normals_declared() -> None:
    cfg = O3DERendererCfg()
    supported = cfg.supported_output_types()
    assert RenderBufferKind.ALBEDO in supported
    assert RenderBufferKind.NORMALS in supported
    assert RenderBufferKind.MOTION_VECTORS not in supported
    for kind in (
        RenderBufferKind.RGB,
        RenderBufferKind.RGBA,
        RenderBufferKind.DEPTH,
        RenderBufferKind.DISTANCE_TO_IMAGE_PLANE,
        RenderBufferKind.DISTANCE_TO_CAMERA,
        RenderBufferKind.RGB_HDR,
        RenderBufferKind.SEMANTIC_SEGMENTATION,
        RenderBufferKind.INSTANCE_SEGMENTATION,
    ):
        assert kind in supported
    for name in ("albedo", "normals"):
        camera = CameraCfg(
            prim_path="/World/camera",
            spawn=PinholeCameraCfg(),
            data_types=[name],
            renderer_cfg=O3DERendererCfg(),
        )
        camera.validate_config()
