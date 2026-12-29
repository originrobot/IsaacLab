# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless CPU contracts for r12 WrenchComposer / InteractiveScene gaps.

These tests must not construct a real Articulation or SimulationContext, and
must not call launch_simulation. Wrench buffer tests use a CPU-only stub asset.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import warp as wp

from isaaclab.scene.interactive_scene import InteractiveScene
from isaaclab.utils.wrench_composer import WrenchComposer
from isaaclab_newton.physics.newton_manager import NewtonManager

pytestmark = [pytest.mark.unit]


def _cpu_asset():
    return SimpleNamespace(num_instances=2, num_bodies=2, device="cpu")


def _scene_with_assets(**named_graphable: bool) -> InteractiveScene:
    """Build a scene shell without InteractiveScene.__init__ or a simulator."""
    scene = InteractiveScene.__new__(InteractiveScene)
    empty = {
        "_articulations": {},
        "_cable_objects": {},
        "_deformable_objects": {},
        "_rigid_objects": {},
        "_surface_grippers": {},
        "_rigid_object_collections": {},
    }
    for name, value in empty.items():
        setattr(scene, name, value)
    for bucket, flag in named_graphable.items():
        getattr(scene, bucket)["item"] = SimpleNamespace(is_graphable=flag)
    return scene


def test_wrench_composer_accepts_on_first_use_and_exposes_pending():
    asset = _cpu_asset()
    composer = WrenchComposer(asset, on_first_use=lambda: None)
    assert hasattr(composer, "pending")
    assert composer.pending is False
    param = inspect.signature(WrenchComposer.__init__).parameters["on_first_use"]
    assert param.default is None


def test_on_first_use_fires_once_and_pending_tracks_activation_and_reset():
    asset = _cpu_asset()
    calls: list[str] = []
    composer = WrenchComposer(asset, on_first_use=lambda: calls.append("first"))
    with wp.ScopedDevice("cpu"):
        force = wp.array([[[1.0, 0.0, 0.0]]], dtype=wp.vec3f, device="cpu")
        composer.add_forces_and_torques_index(force, env_ids=[0], body_ids=[0])
        assert calls == ["first"]
        assert composer.pending is True
        composer.add_forces_and_torques_index(force, env_ids=[0], body_ids=[0])
        assert calls == ["first"]
        composer.reset()
        assert composer.pending is False
        composer.add_forces_and_torques_index(force, env_ids=[0], body_ids=[0])
        assert calls == ["first"]
        assert composer.pending is True


def test_interactive_scene_is_graphable_aggregates_writer_assets():
    assert isinstance(inspect.getattr_static(InteractiveScene, "is_graphable"), property)
    all_true = _scene_with_assets(_articulations=True, _rigid_objects=True)
    assert all_true.is_graphable is True
    one_false = _scene_with_assets(_articulations=True, _rigid_objects=False)
    assert one_false.is_graphable is False


def test_newton_manager_handle_actions_uses_scene_is_graphable():
    registered: list = []
    scene = _scene_with_assets(_articulations=True)
    scene.write_data_to_sim = lambda: registered.append("write")
    actions = SimpleNamespace(is_graphable=True, apply_action=lambda: registered.append("act"))
    fake = SimpleNamespace(
        _handled_actions=(actions, scene),
        backend=SimpleNamespace(handles_actions=False),
        register_pre_actuator_callback=lambda fn: registered.append(fn),
    )
    NewtonManager._handle_actions(fake)
    assert fake.backend.handles_actions is True
    assert len(registered) == 2

    blocked = _scene_with_assets(_articulations=False)
    blocked.write_data_to_sim = lambda: None
    fake_blocked = SimpleNamespace(
        _handled_actions=(actions, blocked),
        backend=SimpleNamespace(handles_actions=False),
        register_pre_actuator_callback=lambda fn: registered.append(fn),
    )
    NewtonManager._handle_actions(fake_blocked)
    assert fake_blocked.backend.handles_actions is False