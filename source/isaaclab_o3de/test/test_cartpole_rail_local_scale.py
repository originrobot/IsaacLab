# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Kitless: Cartpole rail visual stays a Y-long identity-rotated local cube.

The slider body is identity-oriented at reset. The authored rail mesh is scaled
along local Y. A swapped axis or extra local rotation would reverse the rail
slope relative to OVRTX under the shared capture camera.
"""

from __future__ import annotations

import pytest

from isaaclab_o3de.visualizers.clone_source_visuals import decompose

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

# USD row-vector local transform of /cartpole/slider/visuals/mesh_0.
SLIDER_LOCAL = [
    [0.03, 0.0, 0.0, 0.0],
    [0.0, 8.0, 0.0, 0.0],
    [0.0, 0.0, 0.06, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]


def test_cartpole_slider_local_scale_is_y_long_identity_rotation():
    pose = decompose(SLIDER_LOCAL)
    assert pose["position"] == pytest.approx([0.0, 0.0, 0.0])
    assert pose["quaternion"] == pytest.approx([0.0, 0.0, 0.0, 1.0])
    assert pose["scale"] == pytest.approx([0.03, 8.0, 0.06])
    assert pose["scale"][1] > pose["scale"][0] * 10
    assert pose["scale"][1] > pose["scale"][2] * 10
