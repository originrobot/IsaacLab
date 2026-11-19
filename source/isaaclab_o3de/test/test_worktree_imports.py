# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The tests run this checkout's sources (MyIsaacLab), not another IsaacLab tree."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import isaaclab_o3de
from isaaclab_o3de.visualizers.o3de_visualizer_cfg import O3DEBackendCfg

import isaaclab

REPO_ROOT = Path(__file__).resolve().parents[3]


def _in_checkout(path: str, package: str) -> bool:
    return Path(path).resolve().is_relative_to((REPO_ROOT / "source" / package / package).resolve())


def test_this_run_imports_this_checkouts_packages():
    assert _in_checkout(isaaclab_o3de.__file__, "isaaclab_o3de")
    assert _in_checkout(isaaclab.__file__, "isaaclab")
    # Present on the 45 adapter; the old combined visualizer config class no longer exists.
    assert O3DEBackendCfg().strict_terrain_check is True
    assert O3DEBackendCfg().visualizer_type == "o3de"


def test_subprocesses_of_this_run_import_this_checkouts_packages(tmp_path):
    probe = "import isaaclab, isaaclab_o3de; print(isaaclab.__file__); print(isaaclab_o3de.__file__)"
    result = subprocess.run(
        [sys.executable, "-c", probe], cwd=tmp_path, capture_output=True, text=True, check=True, timeout=120
    )
    isaaclab_file, o3de_file = result.stdout.split()
    assert _in_checkout(isaaclab_file, "isaaclab")
    assert _in_checkout(o3de_file, "isaaclab_o3de")
