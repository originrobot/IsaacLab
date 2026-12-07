# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Phase 2 follow-up kitless tests for the delivered A.2 distance_to_camera formula.

These tests cover the conversion helpers and the declaration already
present in ``supported_output_types()``. They do not open a real Native Host.
Cloud unconditionally accepted ``distance_to_camera`` on 2026-11-30 against
the existing e2e5 official read_output evidence; this wording update is not
a new close.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp

from isaaclab.renderers.output_contract import RenderBufferKind

from isaaclab_o3de.renderers.o3de_renderer import (
    O3DERendererError,
    apply_depth_clipping_behavior,
    apply_distance_to_camera,
    distance_to_camera_ray_scale,
)
from isaaclab_o3de.renderers.o3de_renderer_cfg import O3DERendererCfg

WIDTH = 320
HEIGHT = 320
FX = WIDTH * 24.0 / 20.955
FY = HEIGHT * 24.0 / 20.955
CX = 0.5 * WIDTH
CY = 0.5 * HEIGHT
NEAR = 0.1
FAR = 20.0


def _radial_theory(z_plane: float, u: int, v: int) -> float:
    """Independent reconstruction of R03 ``_radial_theory`` (pixel center)."""
    x = (float(u) + 0.5 - CX) / FX
    y = (float(v) + 0.5 - CY) / FY
    return float(z_plane) * math.sqrt(1.0 + x * x + y * y)


def _raw_plane(z: float, *, miss_mask: np.ndarray | None = None) -> np.ndarray:
    buf = np.full((HEIGHT, WIDTH), np.float32(z), dtype=np.float32)
    if miss_mask is not None:
        buf[miss_mask] = np.float32(FAR)
    return buf


def test_ray_scale_matches_r03_radial_theory_at_center_and_offaxis():
    scale = distance_to_camera_ray_scale(WIDTH, HEIGHT, fx=FX, fy=FY, cx=CX, cy=CY)
    assert scale.shape == (HEIGHT, WIDTH)
    assert scale.dtype == np.float32
    # Optical axis sits on the 159.5 / 159.5 boundary; pixels 159 and 160 are symmetric.
    assert scale[159, 159] == pytest.approx(scale[160, 160], rel=0, abs=1e-7)
    for u, v in ((160, 160), (10, 10), (310, 40), (160, 10), (0, 0), (319, 319)):
        expected = _radial_theory(1.0, u, v)
        assert float(scale[v, u]) == pytest.approx(expected, rel=0, abs=2e-6)


def test_apply_distance_to_camera_on_fronto_plane_matches_known_z_expected():
    z_expected = 2.0
    raw = _raw_plane(z_expected)
    converted = apply_distance_to_camera(
        raw, near=NEAR, far=FAR, behavior="none", fx=FX, fy=FY, cx=CX, cy=CY
    )
    assert converted.dtype == np.float32
    # Every pixel is a hit; GT is spawn/plane z_expected, not the measured center.
    for v in range(0, HEIGHT, 17):
        for u in range(0, WIDTH, 17):
            assert float(converted[v, u]) == pytest.approx(_radial_theory(z_expected, u, v), rel=0, abs=2e-6)
    # Off-axis ring used by R03 (radius 150 px) must not stay at plane depth.
    ring = []
    for deg in range(0, 360, 30):
        rad = math.radians(deg)
        u = int(round(WIDTH // 2 + 150 * math.cos(rad)))
        v = int(round(HEIGHT // 2 + 150 * math.sin(rad)))
        ring.append((u, v, float(converted[v, u]), _radial_theory(z_expected, u, v)))
    mean_converted = sum(item[2] for item in ring) / len(ring)
    mean_theory = sum(item[3] for item in ring) / len(ring)
    assert abs(mean_converted - mean_theory) < 2e-6
    assert abs(mean_converted - z_expected) > 0.08


@pytest.mark.parametrize("behavior, miss_value", [("none", np.inf), ("zero", 0.0), ("max", FAR)])
def test_miss_pixels_follow_clipping_and_are_not_hypot_scaled(behavior, miss_value):
    miss = np.zeros((HEIGHT, WIDTH), dtype=bool)
    miss[0:8, :] = True
    miss[-8:, :] = True
    raw = _raw_plane(5.0, miss_mask=miss)
    converted = apply_distance_to_camera(
        raw, near=NEAR, far=FAR, behavior=behavior, fx=FX, fy=FY, cx=CX, cy=CY
    )
    # Corner / border miss pixels must equal the clipping sentinel, not far * scale.
    for u, v in ((0, 0), (319, 0), (0, 319), (319, 319), (160, 0)):
        got = float(converted[v, u])
        if math.isinf(miss_value):
            assert math.isinf(got) and got > 0
        else:
            assert got == pytest.approx(miss_value, rel=0, abs=0.0)
    # A hit pixel is scaled.
    assert float(converted[160, 160]) == pytest.approx(_radial_theory(5.0, 160, 160), rel=0, abs=2e-6)


def test_euclidean_overflow_clamped_strictly_above_far():
    # A near-far hit at the corner has d_camera > far, while the image-plane z is still a hit.
    z = 18.0
    raw = _raw_plane(z)
    # Confirm the corner theoretically exceeds far.
    corner = _radial_theory(z, 0, 0)
    assert corner > FAR
    # A near-center pixel at z=18 stays at or below far.
    center = _radial_theory(z, 160, 160)
    assert center <= FAR

    none = apply_distance_to_camera(
        raw, near=NEAR, far=FAR, behavior="none", fx=FX, fy=FY, cx=CX, cy=CY
    )
    assert math.isinf(float(none[0, 0])) and float(none[0, 0]) > 0
    assert float(none[160, 160]) == pytest.approx(center, rel=0, abs=2e-6)
    # Strictly greater than far: a value exactly equal to far must remain far (hit).
    # Construct one pixel whose scale * z == far by using z = far (but that is miss).
    # Instead check the official rule on a synthetic finite value via a tight z.
    # behavior max/zero replace the overflow inf after the clamp.
    zero = apply_distance_to_camera(
        raw, near=NEAR, far=FAR, behavior="zero", fx=FX, fy=FY, cx=CX, cy=CY
    )
    assert float(zero[0, 0]) == 0.0
    maxed = apply_distance_to_camera(
        raw, near=NEAR, far=FAR, behavior="max", fx=FX, fy=FY, cx=CX, cy=CY
    )
    assert float(maxed[0, 0]) == pytest.approx(FAR, rel=0, abs=0.0)


def test_value_equal_to_far_after_scale_is_not_clamped():
    """Official clamp is strictly greater than far; equality stays finite."""
    # Pick a pixel and a z such that z * scale == far exactly, and z < far (hit).
    scale = distance_to_camera_ray_scale(WIDTH, HEIGHT, fx=FX, fy=FY, cx=CX, cy=CY)
    u, v = 0, 0
    z = np.float32(FAR / float(scale[v, u]))
    assert z < FAR
    raw = np.full((HEIGHT, WIDTH), np.float32(1.0), dtype=np.float32)
    raw[v, u] = z
    converted = apply_distance_to_camera(
        raw, near=NEAR, far=FAR, behavior="none", fx=FX, fy=FY, cx=CX, cy=CY
    )
    assert math.isfinite(float(converted[v, u]))
    assert float(converted[v, u]) == pytest.approx(FAR, rel=0, abs=2e-5)


def test_apply_distance_to_camera_fail_closed_on_illegal_inputs():
    raw = _raw_plane(2.0)
    with pytest.raises(O3DERendererError, match="invalid pinhole intrinsics"):
        apply_distance_to_camera(raw, near=NEAR, far=FAR, behavior="none", fx=0.0, fy=FY, cx=CX, cy=CY)
    with pytest.raises(O3DERendererError, match="invalid pinhole intrinsics"):
        apply_distance_to_camera(raw, near=NEAR, far=FAR, behavior="none", fx=FX, fy=float("nan"), cx=CX, cy=CY)
    with pytest.raises(O3DERendererError, match="invalid depth_clipping_behavior"):
        apply_distance_to_camera(raw, near=NEAR, far=FAR, behavior="newton_zero", fx=FX, fy=FY, cx=CX, cy=CY)
    with_nan = raw.copy()
    with_nan[10, 10] = np.float32(np.nan)
    with pytest.raises(O3DERendererError, match="unrecognizable / illegal sentinel"):
        apply_distance_to_camera(with_nan, near=NEAR, far=FAR, behavior="none", fx=FX, fy=FY, cx=CX, cy=CY)


def test_image_plane_conversion_unchanged_on_same_buffer():
    raw = _raw_plane(4.0)
    raw[0, 0] = np.float32(FAR)
    plane = apply_depth_clipping_behavior(raw, near=NEAR, far=FAR, behavior="none")
    assert math.isinf(float(plane[0, 0]))
    assert float(plane[160, 160]) == pytest.approx(4.0, rel=0, abs=0.0)


def test_distance_to_camera_is_declared_after_host_formula_close():
    cfg = O3DERendererCfg()
    supported = cfg.supported_output_types()
    names = {str(kind) for kind in supported}
    assert "distance_to_camera" in names
    assert RenderBufferKind.DISTANCE_TO_CAMERA in supported
    assert supported[RenderBufferKind.DISTANCE_TO_CAMERA].channels == 1
    assert supported[RenderBufferKind.DISTANCE_TO_CAMERA].dtype is wp.float32
    assert RenderBufferKind.DEPTH in supported
    assert RenderBufferKind.DISTANCE_TO_IMAGE_PLANE in supported
    assert RenderBufferKind.RGB in supported
    assert RenderBufferKind.RGBA in supported
    assert RenderBufferKind.RGB_HDR in supported
    assert supported[RenderBufferKind.DEPTH].channels == 1
    assert supported[RenderBufferKind.DEPTH].dtype is wp.float32
    assert cfg.headless is False
    with pytest.raises(ValueError, match="headless=True remains fail-closed"):
        O3DERendererCfg(headless=True)
    assert cfg.frame_transport == "dx12_gpu_copy"
