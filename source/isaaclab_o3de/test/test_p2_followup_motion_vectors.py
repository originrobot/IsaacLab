# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Phase 2 leftover kitless tests for motion_vectors (2026-12-03).

These tests cover unpack helpers, construction-time declaration, and
fail-closed paths. They do not open a real Native Host. Official Host
value-domain evidence is in the 2026-12-03 author archive.
"""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from isaaclab.renderers.output_contract import RenderBufferKind
from isaaclab.sensors.camera.camera_cfg import CameraCfg, PinholeCameraCfg

from isaaclab_o3de.renderers.o3de_renderer import (
    O3DERendererError,
    is_motion_r16g16_float,
    unpack_motion_r16g16_float,
)
from isaaclab_o3de.renderers.o3de_renderer_cfg import O3DERendererCfg


def test_unpack_motion_r16g16_float_tight_and_pitched() -> None:
    width, height = 4, 3
    src = np.zeros((height, width, 2), dtype=np.float16)
    src[1, 2] = np.array([0.0575, -0.125], dtype=np.float16)
    raw = src.tobytes()
    out = unpack_motion_r16g16_float(raw, width, height)
    assert out.shape == (height, width, 2)
    assert out.dtype == np.float32
    assert float(out[1, 2, 0]) == pytest.approx(float(np.float16(0.0575)))
    assert float(out[1, 2, 1]) == pytest.approx(float(np.float16(-0.125)))
    assert np.isfinite(out).all()

    pitch = width * 4 + 8
    pitched = bytearray(pitch * height)
    tight = width * 4
    for y in range(height):
        pitched[y * pitch : y * pitch + tight] = raw[y * tight : (y + 1) * tight]
    out2 = unpack_motion_r16g16_float(bytes(pitched), width, height, bytes_per_row=pitch)
    assert np.array_equal(out, out2)


def test_unpack_motion_rejects_short_buffer_and_nonfinite() -> None:
    # Default pitch inferred from a too-short payload is itself illegal.
    with pytest.raises(O3DERendererError, match="bytes_per_row=1 is smaller than 8"):
        unpack_motion_r16g16_float(b"\x00\x00", 2, 2)
    # Legal pitch, payload shorter than height * pitch.
    with pytest.raises(O3DERendererError, match="smaller than declared descriptor"):
        unpack_motion_r16g16_float(b"\x00\x00", 2, 2, bytes_per_row=8)
    bad = np.zeros((1, 1, 2), dtype=np.float16)
    bad[0, 0, 0] = np.float16(np.nan)
    with pytest.raises(O3DERendererError, match="non-finite"):
        unpack_motion_r16g16_float(bad.tobytes(), 1, 1)


def test_is_motion_format_token() -> None:
    assert is_motion_r16g16_float("R16G16_FLOAT")
    assert is_motion_r16g16_float("DXGI_FORMAT_R16G16_FLOAT")
    assert not is_motion_r16g16_float("R16G16B16A16_FLOAT")
    assert not is_motion_r16g16_float("R16G16_SNORM")
    assert not is_motion_r16g16_float("R8G8B8A8_UNORM")


def test_motion_vectors_is_declared_after_host_value_domain() -> None:
    cfg = O3DERendererCfg()
    supported = cfg.supported_output_types()
    # PTC-70 Host: official first-frame domain did not close; keep fail-closed.
    assert RenderBufferKind.MOTION_VECTORS not in supported
    # Already delivered kinds must not regress.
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
    assert RenderBufferKind.ALBEDO in supported
    assert RenderBufferKind.NORMALS in supported
    assert RenderBufferKind.MOTION_VECTORS not in supported
    camera = CameraCfg(
        prim_path="/World/camera",
        spawn=PinholeCameraCfg(),
        data_types=["motion_vectors"],
        renderer_cfg=O3DERendererCfg(),
    )
    with pytest.raises(ValueError, match="only supports data types|motion_vectors"):
        camera.validate_config()
    assert cfg.headless is False


@pytest.mark.parametrize("kind", ["motion_vectors", "simple_shading_full_mdl", "instance_id_segmentation_fast"])
def test_remaining_undeclared_kinds_stay_fail_closed(kind: str) -> None:
    camera = CameraCfg(
        prim_path="/World/camera",
        spawn=PinholeCameraCfg(),
        data_types=[kind],
        renderer_cfg=O3DERendererCfg(),
    )
    with pytest.raises(ValueError, match="only supports data types"):
        camera.validate_config()
    assert kind not in {str(k) for k in O3DERendererCfg().supported_output_types()}
