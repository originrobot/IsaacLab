# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless import regression for the r11 Newton Articulation memory API block.

The factory import of ``isaaclab_newton.assets.articulation.articulation`` must
succeed and see ``resolve_ids`` / ``write_2d_with_mask`` on
``isaaclab.utils.warp.memory``. This must not construct an Articulation, open
SimulationContext, or call launch_simulation.
"""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit]

_EXPECTED_ARTICULATION = Path(
    r"C:\Users\cloud.jin\Workspace\IsaacLab\source\isaaclab_newton\isaaclab_newton\assets\articulation\articulation.py"
)


def test_memory_module_exports_head_selection_helpers():
    memory = importlib.import_module("isaaclab.utils.warp.memory")
    assert callable(getattr(memory, "resolve_ids", None))
    assert callable(getattr(memory, "write_2d_with_mask", None))
    assert callable(getattr(memory, "resolve_1d_mask", None))
    param = inspect.signature(memory.resolve_1d_mask).parameters["scratch_mask"]
    assert param.default is not inspect.Parameter.empty


def test_newton_articulation_module_imports_without_instantiation():
    module = importlib.import_module("isaaclab_newton.assets.articulation.articulation")
    assert Path(module.__file__).resolve() == _EXPECTED_ARTICULATION.resolve()
    assert inspect.isclass(module.Articulation)
    # The module imports SimulationContext at top level (name only). This test
    # does not call Articulation(), SimulationContext.instance(), or launch_simulation.