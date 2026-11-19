"""Kitless env_mask contract tests. No Articulation() or SimulationContext()."""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import torch
import warp as wp

from isaaclab.actuators import ActuatorCollection, DelayedPDActuatorCfg
from isaaclab.actuators.actuator_pd import DelayedPDActuator, IdealPDActuator, ImplicitActuator
from isaaclab.actuators.newton.adapter import NewtonActuatorAdapter

_OFFICIAL_COLLECTION_TEST = (
    Path(__file__).resolve().parents[2] / "isaaclab" / "test" / "actuators" / "test_actuator_collection.py"
)


def _load_official_fakes():
    spec = importlib.util.spec_from_file_location("_official_actuator_collection_fakes", _OFFICIAL_COLLECTION_TEST)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class RecordingControl:
    """Official FakeActuatorControl plus a reset_native_actuators that accepts env_mask."""

    def __init__(self, official_fake, **kwargs):
        self._inner = official_fake(**kwargs)
        self.native_resets: list[tuple[object, object]] = []

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def reset_native_actuators(self, env_ids, env_mask=None):
        self.native_resets.append((env_ids, env_mask))


def test_collection_and_pd_and_adapter_reset_signatures_accept_env_mask():
    """The live Articulation.reset call shape is reset(env_ids, env_mask)."""
    for cls in (ActuatorCollection, ImplicitActuator, IdealPDActuator, DelayedPDActuator, NewtonActuatorAdapter):
        inspect.signature(cls.reset).bind(object(), None, None)


def test_collection_reset_forwards_mask_and_prefers_it_over_env_ids():
    official = _load_official_fakes()
    control = RecordingControl(official.FakeActuatorControl, num_envs=4, device="cpu")
    collection = ActuatorCollection({"all": official._implicit_cfg()}, control)
    env_mask = wp.array([False, True, False, True], dtype=wp.bool, device="cpu")

    collection.reset(env_ids=[0], env_mask=env_mask)

    assert len(control.native_resets) == 1
    forwarded_ids, forwarded_mask = control.native_resets[0]
    assert forwarded_ids == slice(None)
    assert forwarded_mask is env_mask


def test_delayed_pd_mask_reset_leaves_unselected_envs_untouched():
    official = _load_official_fakes()
    control = RecordingControl(official.FakeActuatorControl, num_envs=4, device="cpu")
    cfg = DelayedPDActuatorCfg(joint_names_expr=[".*"], stiffness=1.0, damping=0.0, min_delay=2, max_delay=2)
    collection = ActuatorCollection({"delayed": cfg}, control)
    buffers = collection["delayed"]._delay_buffers
    for delay_buffer in buffers:
        delay_buffer.set_time_lag(1)
    for _ in range(3):
        collection.compute()
    env_mask = wp.array([False, True, False, True], dtype=wp.bool, device="cpu")

    collection.reset(env_ids=[0], env_mask=env_mask)

    selected = torch.tensor([False, True, False, True])
    for delay_buffer in buffers:
        torch.testing.assert_close(delay_buffer.time_lags.cpu(), torch.where(selected, 2, 1).to(torch.int))
        torch.testing.assert_close(delay_buffer.num_pushes.cpu(), torch.where(selected, 0, 3).to(torch.long))


class _FakeState:
    def __init__(self):
        self.masks: list[list[bool] | None] = []

    def reset(self, mask):
        self.masks.append(None if mask is None else [bool(x) for x in wp.to_torch(mask).cpu().tolist()])


class _FakeNewtonActuator:
    def __init__(self, indices, device):
        self.indices = wp.array(indices, dtype=wp.uint32, device=device)
        self.states = [_FakeState(), _FakeState()]
        self._i = 0

    def state(self):
        st = self.states[self._i]
        self._i += 1
        return st


def test_adapter_mask_reset_resets_only_selected_env_states():
    device = "cpu"
    num_envs, num_joints = 3, 2
    indices = [env * num_joints + dof for env in range(num_envs) for dof in range(num_joints)]
    act = _FakeNewtonActuator(indices, device)
    adapter = NewtonActuatorAdapter([act], num_envs, num_joints, dof_offset=0, device=device)
    env_mask = wp.array([True, False, True], dtype=wp.bool, device=device)

    adapter.reset(env_ids=[0], env_mask=env_mask)

    expected = [True, True, False, False, True, True]
    assert adapter._states_a[0].masks == [expected]
    assert adapter._states_b[0].masks == [expected]
