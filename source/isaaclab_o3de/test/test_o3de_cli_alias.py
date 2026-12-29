# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless validation of the ``--viz o3de`` registration on the isaaclab 45 contract.

A ``--viz`` selection is parsed by the Kit launcher (``--visualizer`` / ``--viz``, comma-separated
names, no argparse choices) and resolved by :func:`isaaclab.app.sim_launcher.validate_launch`
against its ``visualizer_types`` map. The ``o3de`` entry constructs
:class:`~isaaclab.visualizers.VisualizerCfg` with :class:`~isaaclab_o3de.visualizers.O3DEBackendCfg`.

The 28-era SimulationContext default-visualizer factory and the old combined
visualizer config class (a VisualizerCfg subclass) no longer exist; those tests were
replaced rather than skipped. This checkout adds ``isaaclab-o3de`` as a workspace dependency
and ``sim_launcher`` imports ``O3DEBackendCfg`` at module level, so a missing-package skip
path is no longer part of this hook.
"""

import pytest
from isaaclab_o3de.visualizers import O3DEBackendCfg

from isaaclab.app.sim_launcher import validate_launch
from isaaclab.sim import SimulationCfg
from isaaclab.visualizers import VisualizerCfg
from isaaclab.visualizers.visualizer_cfg import VISUALIZER_TYPES

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_o3de_is_a_canonical_visualizer_type():
    """``o3de`` is registered next to the built-in visualizer types."""
    assert "o3de" in VISUALIZER_TYPES
    assert O3DEBackendCfg().visualizer_type == "o3de"
    class_type = str(O3DEBackendCfg().class_type)
    assert "O3DEVisualizer" in class_type


@pytest.mark.parametrize(
    "value",
    ["o3de", ["o3de"]],
)
def test_validate_launch_resolves_viz_o3de(value):
    """``--viz o3de`` (string or already-split list) builds a VisualizerCfg with O3DEBackendCfg."""
    cfg = SimulationCfg()
    validate_launch(cfg, {"visualizer": value})
    assert len(cfg.visualizer_cfgs) == 1
    viewer = cfg.visualizer_cfgs[0]
    assert isinstance(viewer, VisualizerCfg)
    assert isinstance(viewer.backend, O3DEBackendCfg)
    assert viewer.backend.visualizer_type == "o3de"


def test_validate_launch_resolves_csv_with_another_backend():
    """A comma-separated ``--viz`` list can include ``o3de`` beside a built-in backend."""
    cfg = SimulationCfg()
    validate_launch(cfg, {"visualizer": "rerun,o3de"})
    types = [viewer.backend.visualizer_type for viewer in cfg.visualizer_cfgs]
    assert types == ["rerun", "o3de"]
    assert isinstance(cfg.visualizer_cfgs[1].backend, O3DEBackendCfg)


def test_validate_launch_rejects_unknown_visualizer():
    """An unknown ``--viz`` name still fails against the 45 registry."""
    with pytest.raises(ValueError, match="Invalid visualizer selection"):
        validate_launch(SimulationCfg(), {"visualizer": ["not_a_visualizer"]})
