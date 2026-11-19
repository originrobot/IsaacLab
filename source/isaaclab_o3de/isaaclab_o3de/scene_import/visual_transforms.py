# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""4x4 transform helpers for mesh visuals: axis correction and TRS decomposition.

Matrices are **column-vector** 4x4 nested sequences in meters (``p' = M · p``, translation in the
last column), the convention of the USD→glTF kit's ``local_to_link``/``local_to_world``. The O3DE
side composes an entity transform (translation, rotation, uniform scale 1) with a per-axis
non-uniform scale applied first, i.e. ``T · R · S`` — so a visual must decompose into exactly
that, and shear or mirroring cannot be represented.

Pure Python on purpose: the scene-import modules stay importable without numpy or Kit.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

Mat4 = tuple[tuple[float, float, float, float], ...]
"""A column-vector 4x4 matrix as four row tuples."""

RZ_180: Mat4 = (
    (-1.0, 0.0, 0.0, 0.0),
    (0.0, -1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)
"""``Rz(180°)``: the residual rotation of kit v1 products (``Rx(-90°)`` export, then O3DE's import)."""


class TransformError(ValueError):
    """Raised when a visual transform is not a finite, affine ``T · R · S`` matrix."""


def as_mat4(rows: Sequence[Sequence[float]]) -> Mat4:
    """Copy a nested 4x4 sequence into a :data:`Mat4` of floats.

    Raises:
        TransformError: If ``rows`` is not 4x4 or carries a non-finite entry.
    """
    if len(rows) != 4 or any(len(row) != 4 for row in rows):
        raise TransformError(f"expected a 4x4 matrix, got {rows!r}.")
    matrix = tuple(tuple(float(value) for value in row) for row in rows)
    if not all(math.isfinite(value) for row in matrix for value in row):
        raise TransformError(f"matrix entries must be finite, got {rows!r}.")
    return matrix  # type: ignore[return-value]


def matmul(lhs: Mat4, rhs: Mat4) -> Mat4:
    """Return ``lhs · rhs``."""
    return tuple(tuple(math.fsum(lhs[row][k] * rhs[k][col] for k in range(4)) for col in range(4)) for row in range(4))  # type: ignore[return-value]


def decompose_trs(
    matrix: Mat4, tolerance: float = 1e-4
) -> tuple[tuple[float, float, float], tuple[float, float, float, float], tuple[float, float, float]]:
    """Split ``matrix = T · R · S`` into translation, rotation quaternion, and per-axis scale.

    Args:
        matrix: Column-vector affine matrix.
        tolerance: Allowed deviation of the affine last row and of the rotation's orthonormality.

    Returns:
        ``(position, quat_xyzw, scale)``; the quaternion is unit length with ``w >= 0``.

    Raises:
        TransformError: If the last row is not ``[0, 0, 0, 1]``, a scale is (near) zero, the
            basis is sheared (scaled columns not mutually orthogonal), or it mirrors
            (negative determinant) — none of which an O3DE entity transform plus non-uniform
            scale can express.
    """
    last_row = matrix[3]
    if any(abs(value - expected) > tolerance for value, expected in zip(last_row, (0.0, 0.0, 0.0, 1.0))):
        raise TransformError(f"last row must be [0, 0, 0, 1] (affine), got {list(last_row)!r}.")
    columns = [tuple(matrix[row][col] for row in range(3)) for col in range(3)]
    scale = tuple(math.sqrt(math.fsum(component * component for component in column)) for column in columns)
    if min(scale) <= 1e-9:
        raise TransformError(f"scale must be non-zero on every axis, got {list(scale)!r}.")
    axes = [tuple(component / length for component in column) for column, length in zip(columns, scale)]
    for first, second in ((0, 1), (0, 2), (1, 2)):
        dot = math.fsum(a * b for a, b in zip(axes[first], axes[second]))
        if abs(dot) > tolerance:
            raise TransformError(
                f"basis is sheared (axes {first} and {second} are not orthogonal, cos = {dot:.6f}); only"
                " translation, rotation, and per-axis scale are supported."
            )
    x_axis, y_axis, z_axis = axes
    cross = (
        x_axis[1] * y_axis[2] - x_axis[2] * y_axis[1],
        x_axis[2] * y_axis[0] - x_axis[0] * y_axis[2],
        x_axis[0] * y_axis[1] - x_axis[1] * y_axis[0],
    )
    if math.fsum(a * b for a, b in zip(cross, z_axis)) < 0.0:
        raise TransformError("transform mirrors (negative determinant); mirrored visuals are not supported.")
    position = (matrix[0][3], matrix[1][3], matrix[2][3])
    return position, _quat_from_axes(x_axis, y_axis, z_axis), scale  # type: ignore[return-value]


def _quat_from_axes(
    x_axis: Sequence[float], y_axis: Sequence[float], z_axis: Sequence[float]
) -> tuple[float, float, float, float]:
    """Convert an orthonormal right-handed basis (the rotation's columns) to an ``xyzw`` quaternion."""
    # r[row][col] with the axes as columns.
    r00, r10, r20 = x_axis
    r01, r11, r21 = y_axis
    r02, r12, r22 = z_axis
    trace = r00 + r11 + r22
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        w, x, y, z = 0.25 * s, (r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = 2.0 * math.sqrt(1.0 + r00 - r11 - r22)
        w, x, y, z = (r21 - r12) / s, 0.25 * s, (r01 + r10) / s, (r02 + r20) / s
    elif r11 > r22:
        s = 2.0 * math.sqrt(1.0 + r11 - r00 - r22)
        w, x, y, z = (r02 - r20) / s, (r01 + r10) / s, 0.25 * s, (r12 + r21) / s
    else:
        s = 2.0 * math.sqrt(1.0 + r22 - r00 - r11)
        w, x, y, z = (r10 - r01) / s, (r02 + r20) / s, (r12 + r21) / s, 0.25 * s
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    sign = -1.0 if w < 0.0 else 1.0
    return (sign * x / norm, sign * y / norm, sign * z / norm, sign * w / norm)
