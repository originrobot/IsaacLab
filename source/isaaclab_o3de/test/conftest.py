# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared fixtures for the ``isaaclab_o3de`` tests."""

from __future__ import annotations

import pytest
from isaaclab_o3de.scene_import import project_files
from isaaclab_o3de.visualizers.o3de_visualizer_cfg import O3DE_PROJECT_CHECK_ENV_VAR, O3DE_PROJECT_PATH_ENV_VAR


@pytest.fixture(autouse=True)
def no_o3de_project_on_this_machine(monkeypatch):
    """Keep the default-on project check away from the O3DE projects and launcher of the machine running the tests.

    :meth:`O3DEVisualizer.initialize` looks for the O3DE project (the process on the bridge port, else
    ``IsaacLabO3DEProject*`` folders next to the checkout); a test that wants a project sets one up itself.
    """
    monkeypatch.setattr(project_files, "default_search_dirs", lambda: [])
    monkeypatch.setattr(project_files, "listening_process", lambda port: None)
    monkeypatch.delenv(O3DE_PROJECT_PATH_ENV_VAR, raising=False)
    monkeypatch.delenv(O3DE_PROJECT_CHECK_ENV_VAR, raising=False)
