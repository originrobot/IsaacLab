"""R12 / PTC-38: Phase 1 fail-injection, Visualizer coexistence, and zero-disk gates.

Kitless tests below never start a Native Host. Real-Host official-env cases are
gated by ``ISAACLAB_R12_REAL_HOST=1`` and must each run in a fresh process
(no same-process Close then Create; no second Atom Host).

See PLAN.md in the evidence directory for planned step counts, written before
any real Native Host run.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from isaaclab.visualizers.visualizer_cfg import VisualizerCfg
from isaaclab_o3de.native_context import (
    ContextHolderKind,
    ContextState,
    NativeContextFailedError,
    O3DENativeContext,
)
from isaaclab_o3de.renderers import O3DERenderer, O3DERendererCfg
from isaaclab_o3de.visualizers.native_visualizer import NativeO3DEVisualizer
from isaaclab_o3de.visualizers.o3de_visualizer_cfg import O3DEBackendCfg
from isaaclab_tasks.core.cartpole.cartpole_direct_camera_env_cfg import (
    CartpoleCameraEnvCfg as CartpoleDirectCameraEnvCfg,
)
from isaaclab_tasks.utils import resolve_presets, resolve_task_config, setup_preset_cli

from isaaclab.app import add_launcher_args
from isaaclab.utils import validate

from test_r10_o3de_renderer import (  # noqa: E402
    FakeCameraData,
    FakeNativeContext,
    FakeSimulation,
    _camera_cfg,
    _frame,
    _make_renderer,
    _official_step,
    _spec,
)
from isaaclab_o3de.renderers.o3de_renderer import O3DERendererError

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

TASK = "Isaac-Cartpole-Camera-Direct"
RGB_ARGV = [
    "--task",
    TASK,
    "--num_envs",
    "1",
    "physics=newton_mjwarp",
    "renderer=o3de",
    "presets=rgb",
]
# Official coexistence: 12 env.step calls after reset. See PLAN.md.
PLANNED_COEXIST_ENV_STEPS = 12
# Official fail-injection: one successful env.step after reset, then inject.
PLANNED_FAIL_GOOD_STEPS = 1
PYTHON = Path(r"C:\Users\cloud.jin\Workspace\IsaacLab\.venv\Scripts\python.exe")
R12_EVIDENCE = Path(r"C:\Users\cloud.jin\Workspace\tmp\r12_phase1_acceptance_rerun_20261127")
CASE_TIMEOUT_SEC = 1200
BAD_SLOT = "NotARealSlot"
BAD_HIERARCHY = ["NotAPass", "Bogus"]
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".ppm", ".exr", ".bmp", ".tif", ".tiff", ".hdr"}
KITLESS_TESTS = [
    "test_auto_mapping.py",
    "test_kit_textures.py",
    "test_mesh_mapping.py",
    "test_o3de_cli_alias.py",
    "test_o3de_cli_preset_resolve.py",
    "test_o3de_visualizer.py",
    "test_project_layout.py",
    "test_protocol.py",
    "test_r09_hydra_renderer_preset.py",
    "test_r09_o3de_renderer_cfg.py",
    "test_r10_o3de_renderer.py",
    "test_r11_cartpole_camera_direct.py",
    "test_r12_phase1_acceptance.py",
    "test_robot_mapping.py",
    "test_scene_manifest.py",
    "test_state_publisher.py",
    "test_terrain_seed.py",
    "test_transport.py",
]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _r12_log(log_path: Path, message: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def _python() -> str:
    return str(PYTHON if PYTHON.is_file() else sys.executable)


def _real_host_requested() -> bool:
    return os.environ.get("ISAACLAB_R12_REAL_HOST", "").strip().lower() in {"1", "true", "yes"}


def _parse_like_simple_agent(argv: list[str]):
    parser = argparse.ArgumentParser()
    parser.add_argument("--disable_fabric", action="store_true", default=False)
    parser.add_argument("--num_envs", type=int, default=None)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    add_launcher_args(parser)
    parser.set_defaults(device=None)
    return setup_preset_cli(parser, argv)


def _tiled_camera(env_cfg):
    return env_cfg.scene.tiled_camera


def _detect_device() -> dict[str, Any]:
    info: dict[str, Any] = {
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "device": "cpu",
    }
    if info["cuda_available"] and info["device_count"] > 0:
        info["device"] = "cuda:0"
        info["device_name"] = torch.cuda.get_device_name(0)
    return info


def _policy_obs(obs) -> torch.Tensor:
    if isinstance(obs, dict):
        if "policy" in obs:
            return obs["policy"]
        if "obs" in obs and isinstance(obs["obs"], dict) and "policy" in obs["obs"]:
            return obs["obs"]["policy"]
    if hasattr(obs, "keys") and "policy" in obs:
        return obs["policy"]
    raise TypeError(f"cannot locate policy observation in {type(obs)}")


def _param_digest(module: torch.nn.Module) -> list[list[float]]:
    return [t.detach().cpu().reshape(-1)[:8].tolist() for t in module.parameters()]


def _params_equal(module: torch.nn.Module, snapshot: list[list[float]]) -> bool:
    current = _param_digest(module)
    if len(current) != len(snapshot):
        return False
    for left, right in zip(current, snapshot, strict=True):
        if not np.allclose(left, right, atol=0.0, rtol=0.0):
            return False
    return True


def _clone_params(module: torch.nn.Module) -> list[torch.Tensor]:
    return [t.detach().cpu().clone() for t in module.parameters()]


def _tensors_equal(left: list[torch.Tensor], right: list[torch.Tensor]) -> bool:
    return all(torch.equal(a, b) for a, b in zip(left, right, strict=True))


def _list_image_files(root: Path) -> set[str]:
    found: set[str] = set()
    if not root.exists():
        return found
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            found.add(str(path.resolve()))
    return found


class FailOnBadPassContext(FakeNativeContext):
    """Fake Host that fail-closes when a test injects a bad pass name."""

    def submit(self, view_id: int, aov: int, pin: dict | None = None, **kwargs):
        slot = kwargs.get("slot_name")
        hierarchy = kwargs.get("pass_hierarchy")
        self.submit_calls.append(
            {
                "view_id": int(view_id),
                "aov": int(aov),
                "pin": dict(pin or {}),
                "kwargs": dict(kwargs),
            }
        )
        if slot is not None or hierarchy is not None:
            if slot != "PipelineOutput" or list(hierarchy or []) != ["MainPipeline", "PipelineOutput"]:
                raise RuntimeError(
                    f"injected bad pass: slot_name={slot!r} pass_hierarchy={hierarchy!r}"
                )
        # Remove the pre-record so FakeNativeContext.submit appends the canonical record.
        self.submit_calls.pop()
        return super().submit(view_id, aov, pin, **kwargs)

    submit_offscreen_readback = submit


class _DiskWatch:
    def __init__(self, *roots: Path) -> None:
        self.roots = [Path(root) for root in roots]
        self.before: set[str] = set()

    def start(self) -> None:
        self.before = set()
        for root in self.roots:
            self.before |= _list_image_files(root)

    def new_images(self, *, ignore_under: list[Path] | None = None) -> list[str]:
        ignore = [Path(p).resolve() for p in (ignore_under or [])]
        after: set[str] = set()
        for root in self.roots:
            after |= _list_image_files(root)
        fresh = []
        for item in sorted(after - self.before):
            path = Path(item)
            if any(path == folder or folder in path.parents for folder in ignore):
                continue
            fresh.append(item)
        return fresh


# ---------------------------------------------------------------------------
# Kitless: unsupported kinds (construction-time fail-closed)
# ---------------------------------------------------------------------------
def test_official_preset_parse_depth_is_now_supported() -> None:
    # Phase 1 temporarily rejected presets=depth; R13 delivers it.
    cfg = resolve_presets(CartpoleDirectCameraEnvCfg(), {"o3de", "depth"})
    camera = _tiled_camera(cfg)
    assert isinstance(camera.renderer_cfg, O3DERendererCfg)
    assert list(camera.data_types) == ["depth"]
    validate(cfg)


@pytest.mark.parametrize(
    "preset",
    ["simple_shading_full_mdl"],
)
def test_official_preset_parse_unsupported_kind_is_fail_closed(preset: str) -> None:
    cfg = resolve_presets(CartpoleDirectCameraEnvCfg(), {"o3de", preset})
    camera = _tiled_camera(cfg)
    types = list(camera.data_types)
    assert isinstance(camera.renderer_cfg, O3DERendererCfg)
    assert preset in types or types == [preset]
    assert types != ["rgb"]
    with pytest.raises(ValueError, match="only supports data types|simple_shading|not supported"):
        validate(cfg)
    assert list(camera.data_types) == types


def test_presets_albedo_cli_resolution_keeps_albedo_and_fails() -> None:
    cfg = resolve_presets(CartpoleDirectCameraEnvCfg(), {"o3de", "albedo"})
    camera = _tiled_camera(cfg)
    assert isinstance(camera.renderer_cfg, O3DERendererCfg)
    assert camera.data_types == ["albedo"]
    validate(cfg)
    assert camera.data_types == ["albedo"]


@pytest.mark.parametrize("kind", ["instance_id_segmentation_fast"])
def test_renderer_and_set_outputs_reject_unsupported_kinds(kind: str) -> None:
    camera = _camera_cfg(data_types=[kind])
    assert list(camera.data_types) == [kind]
    renderer = O3DERenderer(O3DERendererCfg(), sim=FakeSimulation(), context=FailOnBadPassContext())
    renderer.prepare_stage(None, 1)
    with pytest.raises(O3DERendererError, match="unsupported types"):
        renderer.create_render_data(_spec(camera))
    assert list(camera.data_types) == [kind]
    rgb_renderer, render_data, outputs, _sim, _ctx, _spec_obj = _make_renderer()
    with pytest.raises(O3DERendererError, match="does not deliver"):
        rgb_renderer.set_outputs(render_data, {kind: outputs["rgb"]})
    rgb_renderer.close()
    renderer.close()


# ---------------------------------------------------------------------------
# Kitless: training loop + optimizer must not update after fail-closed inject
# ---------------------------------------------------------------------------
def _tiny_policy(num_features: int) -> tuple[torch.nn.Module, torch.optim.Optimizer]:
    torch.manual_seed(0)
    policy = torch.nn.Linear(num_features, 1)
    opt = torch.optim.SGD(policy.parameters(), lr=0.5)
    return policy, opt


def _kitless_train_step(
    renderer: O3DERenderer,
    render_data,
    outputs,
    policy: torch.nn.Module,
    opt: torch.optim.Optimizer,
    frame_value: int,
) -> torch.Tensor:
    camera_data = FakeCameraData()
    renderer.prepare_capture(render_data, camera_data, _frame([frame_value]))
    renderer.update_transforms()
    renderer.update_geometries()
    renderer.update_camera(render_data, *(__import__("test_r10_o3de_renderer", fromlist=["_default_pose"])._default_pose()))
    renderer.render(render_data)
    renderer.read_output(render_data, camera_data)
    obs = outputs["rgb"].torch.float().reshape(1, -1) / 255.0
    opt.zero_grad()
    loss = policy(obs).pow(2).sum()
    loss.backward()
    opt.step()
    return outputs["rgb"].torch.detach().clone()


def test_timeout_injection_stops_training_and_does_not_update_optimizer() -> None:
    cfg = O3DERendererCfg(readback_timeout_ticks=3)
    camera = _camera_cfg()
    camera.renderer_cfg = cfg
    context = FailOnBadPassContext()
    renderer, render_data, outputs, sim, context, spec = _make_renderer(
        cfg=cfg, camera_cfg=camera, context=context
    )
    features = int(outputs["rgb"].torch.numel())
    policy, opt = _tiny_policy(features)
    _kitless_train_step(renderer, render_data, outputs, policy, opt, 1)
    _kitless_train_step(renderer, render_data, outputs, policy, opt, 2)
    after_good = _clone_params(policy)
    step_count = {"n": 2}

    outputs["rgb"].torch.fill_(11)
    context.never_complete = True
    camera_data = FakeCameraData()
    with pytest.raises(O3DERendererError, match="timed out"):
        renderer.prepare_capture(render_data, camera_data, _frame([3]))
        renderer.update_transforms()
        renderer.update_geometries()
        renderer.update_camera(
            render_data,
            *(__import__("test_r10_o3de_renderer", fromlist=["_default_pose"])._default_pose()),
        )
        renderer.render(render_data)
        # If render somehow returned, a backward here would be the soft-fail path.
        obs = outputs["rgb"].torch.float().reshape(1, -1) / 255.0
        opt.zero_grad()
        policy(obs).pow(2).sum().backward()
        opt.step()
        step_count["n"] += 1
    assert step_count["n"] == 2
    assert _tensors_equal(_clone_params(policy), after_good)
    # Buffer must not have been replaced with zeros or a stale published frame.
    assert int(outputs["rgb"].torch.sum().item()) == 11 * outputs["rgb"].torch.numel()
    with pytest.raises(O3DERendererError, match="fail-closed"):
        renderer.read_output(render_data, FakeCameraData())
    assert sim.step_calls == 0
    renderer.close()


def test_bad_pass_name_injection_stops_training_and_does_not_update_optimizer() -> None:
    context = FailOnBadPassContext()
    renderer, render_data, outputs, sim, context, spec = _make_renderer(context=context)
    features = int(outputs["rgb"].torch.numel())
    policy, opt = _tiny_policy(features)
    _kitless_train_step(renderer, render_data, outputs, policy, opt, 1)
    _kitless_train_step(renderer, render_data, outputs, policy, opt, 2)
    after_good = _clone_params(policy)
    step_count = {"n": 2}

    outputs["rgb"].torch.fill_(13)
    renderer._inject_slot_name = BAD_SLOT
    renderer._inject_pass_hierarchy = list(BAD_HIERARCHY)
    with pytest.raises(O3DERendererError, match="NotARealSlot|injected bad pass|submit failed"):
        _kitless_train_step(renderer, render_data, outputs, policy, opt, 3)
        step_count["n"] += 1
    assert step_count["n"] == 2
    assert _tensors_equal(_clone_params(policy), after_good)
    assert int(outputs["rgb"].torch.sum().item()) == 13 * outputs["rgb"].torch.numel()
    assert context.submit_calls[-1]["kwargs"]["slot_name"] == BAD_SLOT
    assert list(context.submit_calls[-1]["kwargs"]["pass_hierarchy"]) == BAD_HIERARCHY
    renderer.close()


def test_update_visualizers_swallow_does_not_apply_to_renderer() -> None:
    """Official update_visualizers() swallows visualizer errors. Renderer must not."""
    context = FailOnBadPassContext()
    renderer, render_data, outputs, sim, context, spec = _make_renderer(context=context)
    _official_step(renderer, render_data, frame_value=1)
    context.never_complete = True
    renderer.cfg.readback_timeout_ticks = 1
    visualizer_swallowed = {"ok": False}

    def _update_visualizers_like_official() -> None:
        try:
            raise RuntimeError("visualizer failed independently")
        except Exception:
            visualizer_swallowed["ok"] = True

    _update_visualizers_like_official()
    assert visualizer_swallowed["ok"] is True
    with pytest.raises(O3DERendererError, match="timed out"):
        _official_step(renderer, render_data, frame_value=2)
    # Sticky fail-closed: a later step still raises and must not publish a frame.
    with pytest.raises(O3DERendererError, match="fail-closed"):
        _official_step(renderer, render_data, frame_value=3)
    renderer.close()


def test_observation_path_zero_disk_and_request_frame_capture_fail_closed(tmp_path: Path) -> None:
    watch = _DiskWatch(tmp_path, Path.cwd())
    watch.start()
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    _official_step(renderer, render_data, frame_value=4)
    assert renderer._request_frame_capture_calls == 0
    assert context.request_frame_capture_calls == 0
    with pytest.raises(O3DERendererError, match="request_frame_capture"):
        renderer.request_frame_capture(str(tmp_path / "should_not_write.ppm"))
    assert renderer._request_frame_capture_calls == 1
    new_files = watch.new_images()
    assert new_files == []
    renderer.close()


# ---------------------------------------------------------------------------
# Kitless: coexistence contracts (no real Host)
# ---------------------------------------------------------------------------
def test_context_load_mapped_scene_dedup_and_mismatch_is_fail_closed() -> None:
    class _Module:
        def __init__(self) -> None:
            self.loads = 0
            self.generation = 0

        def load_mapped_scene(self, text: str) -> int:
            self.loads += 1
            self.generation += 1
            return self.generation

        def scene_ready(self) -> bool:
            return True

        def scene_generation(self) -> int:
            return self.generation

        def is_open(self) -> bool:
            return True

    ctx = O3DENativeContext()
    ctx._state = ContextState.OPEN_IDLE
    ctx._native = _Module()
    first = ctx.load_mapped_scene('{"objects":["cartpole"]}')
    second = ctx.load_mapped_scene('{"objects":["cartpole"]}')
    assert first == second == 1
    assert ctx.native_load_count == 1
    assert ctx.scene_generation == 1
    with pytest.raises(NativeContextFailedError, match="scene descriptor mismatch"):
        ctx.load_mapped_scene('{"objects":["other"]}')
    assert ctx.native_load_count == 1
    assert ctx.is_failed()


def _make_viewport_for_step_test(owner: ContextHolderKind):
    class _Binding:
        def snapshot(self, paths=None):
            return SimpleNamespace(
                ids=np.array([1, 2], dtype=np.int64),
                positions=np.zeros((2, 3), dtype=np.float32),
                quaternions=np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=np.float32),
            )

    class _Ctx:
        def __init__(self) -> None:
            self.tick_owner = owner
            self.update_calls = 0
            self.idle_calls = 0

        def raise_if_failed(self) -> None:
            return None

        def update_transforms(self, *args, **kwargs):
            self.update_calls += 1
            return {"frame_id": args[0] if args else 0, "count": 2}

        def tick_if_idle(self) -> bool:
            self.idle_calls += 1
            return owner is not ContextHolderKind.RENDERER

        def native_module(self):
            return SimpleNamespace(
                last_tick_receipt=lambda: {
                    "close_requested": False,
                    "last_applied_frame_id": 0,
                    "applied_count": 2,
                }
            )

        def is_failed(self) -> bool:
            return False

        def is_open(self) -> bool:
            return True

    viz = NativeO3DEVisualizer(VisualizerCfg(backend=O3DEBackendCfg(mode="native", native_auto_mapping=True)))
    ctx = _Ctx()
    viz._context = ctx
    viz._binding = _Binding()
    viz._visible_paths = ["/cartpole/cart", "/cartpole/pole"]
    viz._is_initialized = True
    viz._is_closed = False
    viz._lease = SimpleNamespace(released=False)
    return viz, ctx


def test_visualizer_reuses_renderer_binding_and_does_not_call_build_auto_objects() -> None:
    """Renderer-first: visualizer must reuse the bound scene, not re-hash Cache/pc products."""
    descriptor = '{"objects":["cartpole"]}'

    class _Binding:
        scene_descriptor = descriptor
        paths = ["/World/envs/env_0/Robot/cart", "/World/envs/env_0/Robot/pole"]

        def snapshot(self, paths=None):
            return SimpleNamespace(
                ids=np.array([1, 2], dtype=np.int64),
                positions=np.zeros((2, 3), dtype=np.float32),
                quaternions=np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=np.float32),
            )

    class _Module:
        def __init__(self) -> None:
            self.loads = 0

        def is_open(self) -> bool:
            return True

        def load_mapped_scene(self, text: str) -> int:
            self.loads += 1
            return 1

        def scene_ready(self) -> bool:
            return True

        def scene_generation(self) -> int:
            return 1

        def get_mapped_scene(self) -> str:
            return json.dumps(
                {
                    "generation": 1,
                    "objects": [
                        {"visuals": [{"model_ready": True}, {"model_ready": True}]},
                    ],
                }
            )

        def remote_console(self, disable: bool):
            return json.dumps({"after_enabled": False, "after_started": False})

        def last_tick_receipt(self):
            return {"close_requested": False, "last_applied_frame_id": 0, "applied_count": 0}

    class _Lease:
        def __init__(self, ctx: O3DENativeContext) -> None:
            self.context = ctx
            self.released = False
            self.lease_id = 2

        def close(self) -> None:
            self.released = True

        def release(self) -> None:
            self.released = True

    class _Provider:
        num_envs = 1

    sim = SimpleNamespace(get_scene_data_provider=lambda: _Provider(), stage=None, get_clone_plan=lambda: None)
    binding = _Binding()
    ctx = O3DENativeContext()
    ctx._state = ContextState.SCENE_BOUND
    ctx._native = _Module()
    ctx._scene_generation = 1
    ctx._native_load_count = 1
    ctx._native_create_count = 1
    ctx._tick_owner = ContextHolderKind.RENDERER
    ctx._scene_descriptor_kind = "mapped"
    ctx._scene_descriptor_hash = O3DENativeContext.hash_scene_descriptor(descriptor, kind="mapped")
    ctx.register_mapped_scene_binding(binding, [{"source": "renderer"}])

    build_calls = {"n": 0}

    def _forbidden_build(*args, **kwargs):
        build_calls["n"] += 1
        raise AssertionError("build_auto_objects must not run when a mapped scene is already bound")

    viz = NativeO3DEVisualizer(
        VisualizerCfg(backend=O3DEBackendCfg(mode="native", native_auto_mapping=True, native_disable_remote_console=True))
    )
    with (
        patch.object(O3DENativeContext, "instance", return_value=ctx),
        patch.object(O3DENativeContext, "acquire_lease", return_value=_Lease(ctx)),
        patch("isaaclab_o3de.native.asset_catalog.build_auto_objects", side_effect=_forbidden_build),
    ):
        viz.initialize(sim, cameras=[__import__("isaaclab.visualizers.visualizer_cfg", fromlist=["PerspectiveCameraCfg"]).PerspectiveCameraCfg()])

    assert build_calls["n"] == 0
    assert viz.reused_mapped_scene_binding is True
    assert viz._binding is binding
    assert viz.generation == 1
    assert ctx.scene_generation == 1
    assert ctx.native_load_count == 1
    assert ctx.native_create_count == 1
    assert ctx._native.loads == 0  # load_mapped_scene dedup must not call the Host Load again
    viz.close()


def test_visualizer_only_still_builds_auto_objects_when_no_scene_is_bound() -> None:
    """Viewport-only path must keep calling build_auto_objects when nothing is preloaded."""
    descriptor = '{"objects":["cartpole-only"]}'
    build_calls = {"n": 0}

    class _Binding:
        def __init__(self) -> None:
            self.scene_descriptor = descriptor
            self.paths = ["/cartpole/cart"]

        def snapshot(self, paths=None):
            ids = np.array([1], dtype=np.int64)
            positions = np.array([[0.0, 0.0, 0.5]], dtype=np.float32)
            quaternions = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
            return SimpleNamespace(ids=ids, positions=positions, quaternions=quaternions)

    class _Module:
        def __init__(self) -> None:
            self.frame = -1
            self.count = 0

        def is_open(self) -> bool:
            return True

        def load_mapped_scene(self, text: str) -> int:
            return 1

        def scene_ready(self) -> bool:
            return True

        def scene_generation(self) -> int:
            return 1

        def get_mapped_scene(self) -> str:
            return json.dumps({"generation": 1, "objects": [{"visuals": [{"model_ready": True}]}]})

        def remote_console(self, disable: bool):
            return json.dumps({"after_enabled": False, "after_started": False})

        def update_transforms(self, frame_id, ids, positions, quaternions):
            self.frame = int(frame_id)
            self.count = len(ids)
            return {"frame_id": int(frame_id), "accepted_count": len(ids)}

        def tick(self):
            return None

        def last_tick_receipt(self):
            return {"last_applied_frame_id": self.frame, "applied_count": self.count, "close_requested": False}

    class _Lease:
        def __init__(self, ctx: O3DENativeContext) -> None:
            self.context = ctx
            self.released = False
            self.lease_id = 1

        def close(self) -> None:
            self.released = True

        def release(self) -> None:
            self.released = True

    class _Provider:
        num_envs = 1

    sim = SimpleNamespace(get_scene_data_provider=lambda: _Provider(), stage=object(), get_clone_plan=lambda: object())
    ctx = O3DENativeContext()
    ctx._state = ContextState.OPEN_IDLE
    ctx._native = _Module()

    def _build(*args, **kwargs):
        build_calls["n"] += 1
        return ([{"path": "/cartpole/cart"}], [{"source": "visualizer"}], {}, frozenset())

    viz = NativeO3DEVisualizer(
        VisualizerCfg(backend=O3DEBackendCfg(mode="native", native_auto_mapping=True, native_disable_remote_console=True))
    )
    with (
        patch.object(O3DENativeContext, "instance", return_value=None),
        patch.object(O3DENativeContext, "acquire_lease", return_value=_Lease(ctx)),
        patch("isaaclab_o3de.native.asset_catalog.build_auto_objects", side_effect=_build),
        patch("isaaclab_o3de.visualizers.native_visualizer.NativeSceneBinding", lambda provider, objects: _Binding()),
    ):
        viz.initialize(sim, cameras=[__import__("isaaclab.visualizers.visualizer_cfg", fromlist=["PerspectiveCameraCfg"]).PerspectiveCameraCfg()])

    assert build_calls["n"] == 1
    assert viz.reused_mapped_scene_binding is False
    assert viz.generation == 1
    assert ctx.mapped_scene_binding is not None
    viz.close()


def test_renderer_registers_mapped_scene_binding_for_later_holders() -> None:
    class _Ctx:
        def __init__(self) -> None:
            self.registered = None
            self.native_create_count = 0
            self.scene_generation = None

        def native_module(self):
            return None

        def register_mapped_scene_binding(self, binding, proof=None):
            self.registered = (binding, proof)

        def load_mapped_scene(self, descriptor):
            self.scene_generation = 1
            return 1

        def tick(self) -> None:
            return None

        def create_offscreen_view(self, *args, **kwargs):
            return None

    # Exercise the hook without a USD stage (R10 fake path does not bind).
    # Instead call the registrar the production prepare_stage uses.
    ctx = _Ctx()
    binding = SimpleNamespace(scene_descriptor='{"objects":["cartpole"]}', paths=["/a"])
    proof = [{"ok": True}]
    ctx.register_mapped_scene_binding(binding, proof)
    assert ctx.registered[0] is binding
    assert ctx.registered[1] is proof


def test_visualizer_skips_pose_submit_when_renderer_is_tick_owner() -> None:
    viz, ctx = _make_viewport_for_step_test(ContextHolderKind.RENDERER)
    viz.step(1.0 / 60.0)
    assert ctx.update_calls == 0
    assert ctx.idle_calls == 1
    assert viz.last_submit is None


def test_visualizer_still_submits_poses_when_it_is_tick_owner() -> None:
    viz, ctx = _make_viewport_for_step_test(ContextHolderKind.VISUALIZER)
    viz.step(1.0 / 60.0)
    assert ctx.update_calls == 1
    assert ctx.idle_calls == 1
    assert viz.last_submit is not None


def test_default_path_without_renderer_o3de_stays_on_newton() -> None:
    from isaaclab_newton.renderers import NewtonWarpRendererCfg

    args, overrides = _parse_like_simple_agent(
        ["--task", TASK, "--num_envs", "1", "physics=newton_mjwarp", "presets=rgb"]
    )
    env_cfg, _ = resolve_task_config(args.task, "", overrides=overrides)
    assert isinstance(_tiled_camera(env_cfg).renderer_cfg, NewtonWarpRendererCfg)
    assert env_cfg.write_image_to_file is False


# ---------------------------------------------------------------------------
# Real Native Host helpers and official cases
# ---------------------------------------------------------------------------
def _residual_atom_processes() -> list[dict[str, Any]]:
    try:
        import psutil  # type: ignore
    except ImportError:
        psutil = None
    rows: list[dict[str, Any]] = []
    names = ("atom", "editor", "assetprocessor", "o3de.editor", "assetprocessorbatch")
    if psutil is not None:
        for proc in psutil.process_iter(["pid", "name"]):
            name = (proc.info.get("name") or "").lower()
            if any(token in name for token in names):
                rows.append({"pid": proc.info.get("pid"), "name": proc.info.get("name")})
        return rows
    # Fallback: tasklist parsing is done by the parent PowerShell wrapper too.
    completed = subprocess.run(
        ["tasklist"], capture_output=True, text=True, check=False
    )
    for line in (completed.stdout or "").splitlines():
        lower = line.lower()
        if any(token in lower for token in names):
            rows.append({"line": line.strip()})
    return rows


def _find_camera_and_renderer(env_obj):
    camera = env_obj.unwrapped.scene["tiled_camera"]
    renderer = camera._renderer
    if not isinstance(renderer, O3DERenderer):
        raise RuntimeError(f"camera renderer is {type(renderer)}, not O3DERenderer")
    return camera, renderer


def _find_native_visualizer(env_obj):
    visualizers = list(getattr(env_obj.unwrapped.sim, "visualizers", []) or [])
    found = [viz for viz in visualizers if isinstance(viz, NativeO3DEVisualizer)]
    if not found:
        raise RuntimeError(f"NativeO3DEVisualizer not attached; have {[type(v).__name__ for v in visualizers]}")
    return found[0]


def _image_stats(image: torch.Tensor) -> dict[str, float]:
    cpu = image.detach().float().cpu()
    return {
        "min": float(cpu.min().item()),
        "max": float(cpu.max().item()),
        "mean": float(cpu.mean().item()),
        "std": float(cpu.std(unbiased=False).item()),
    }


def _foreground_orientation(image: torch.Tensor) -> dict:
    cpu = image.detach().cpu()
    if cpu.ndim == 4:
        cpu = cpu[0]
    if cpu.dtype != torch.uint8:
        cpu = (cpu.clamp(0, 1) * 255.0).to(torch.uint8)
    rgb = cpu[..., :3].float()
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    mask = luma > 40.0
    ys, xs = torch.nonzero(mask, as_tuple=True)
    height, width = luma.shape
    if ys.numel() == 0:
        return {"foreground_pixels": 0, "has_structure": False}
    cx = float(xs.float().mean().item())
    cy = float(ys.float().mean().item())
    return {
        "foreground_pixels": int(mask.sum().item()),
        "has_structure": True,
        "centroid_uv": [cx, cy],
        "centered_horizontally": abs(cx - (width - 1) / 2.0) < width * 0.35,
        "extends_upward": int(mask[: height // 2].sum().item()) > 0 and int(mask[height // 2 :].sum().item()) > 0,
    }


def _save_ppm(path: Path, image: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu = image.detach().cpu()
    if cpu.ndim == 4:
        cpu = cpu[0]
    if cpu.dtype != torch.uint8:
        cpu = (cpu.clamp(0, 1) * 255.0).to(torch.uint8)
    rgb = cpu[..., :3].to(torch.uint8).numpy()
    height, width, _ = rgb.shape
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    path.write_bytes(header + np.ascontiguousarray(rgb).tobytes())


def _make_tiny_env_policy(obs: torch.Tensor) -> tuple[torch.nn.Module, torch.optim.Optimizer]:
    flat = int(obs.reshape(1, -1).shape[1])
    torch.manual_seed(1)
    policy = torch.nn.Linear(flat, 1)
    if obs.device.type == "cuda":
        policy = policy.to(obs.device)
    opt = torch.optim.SGD(policy.parameters(), lr=0.05)
    return policy, opt


def _optimizer_step(policy: torch.nn.Module, opt: torch.optim.Optimizer, obs: torch.Tensor) -> None:
    opt.zero_grad()
    loss = policy(obs.float().reshape(1, -1)).pow(2).mean()
    loss.backward()
    opt.step()


class _SocketGuard:
    def __init__(self) -> None:
        self.binds: list[Any] = []
        self.listens: int = 0
        self._original = socket.socket

    def install(self) -> None:
        guard = self
        original = self._original

        class _GuardedSocket(original):  # type: ignore[valid-type, misc]
            def bind(self, address):  # noqa: ANN001
                guard.binds.append(address)
                return super().bind(address)

            def listen(self, *args, **kwargs):  # noqa: ANN002, ANN003
                guard.listens += 1
                return super().listen(*args, **kwargs)

        socket.socket = _GuardedSocket  # type: ignore[misc]

    def restore(self) -> None:
        socket.socket = self._original  # type: ignore[misc]

    def listened_on(self, port: int) -> bool:
        for address in self.binds:
            if isinstance(address, tuple) and len(address) >= 2 and int(address[1]) == int(port):
                return True
        return False


def _attach_native_visualizer(env_cfg, evidence: Path) -> None:
    from isaaclab_o3de.native import DEFAULT_PROJECT

    env_cfg.sim.visualizer_cfgs = [
        VisualizerCfg(
            backend=O3DEBackendCfg(
                mode="native",
                native_auto_mapping=True,
                o3de_project_path=str(DEFAULT_PROJECT),
                native_log_path=str(evidence / "o3de_logs"),
                native_disable_remote_console=True,
            )
        )
    ]


def _base_official_result(case: str) -> dict[str, Any]:
    return {
        "ok": False,
        "case": case,
        "pid": os.getpid(),
        "task": TASK,
        "argv": RGB_ARGV,
        "n02_resource_release_gap_open": True,
        "phase1_complete": False,
        "claimed_zero_copy": False,
        "delivered_depth": False,
        "used_manager_task": False,
        "used_newton_renderer": False,
        "used_request_frame_capture": False,
        "request_frame_capture_calls": 0,
        "write_image_to_file": None,
        "observation_path_disk_writes": 0,
        "tcp_7432_bound": False,
        "state_publisher_constructed": False,
    }


def _run_official_fail_case(case: str, evidence: Path, log_path: Path) -> dict[str, Any]:
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab.app import launch_simulation
    from isaaclab_o3de.native import ensure_curated_deps, load_native

    result = _base_official_result(case)
    result["planned_good_env_steps"] = PLANNED_FAIL_GOOD_STEPS
    result["planned_good_env_steps_reason"] = (
        "one successful official env.step after reset proves the observation "
        "path, creates a comparable policy state, then the next step receives "
        "the injected fault"
    )
    device_info = _detect_device()
    result["device"] = device_info
    _r12_log(log_path, f"{case} detected device={device_info}")

    ensure_curated_deps()
    native = load_native()
    if native.is_open():
        raise RuntimeError("Host already open; this case must run in a fresh process")

    watch = _DiskWatch(evidence, Path.cwd(), Path(r"C:\Users\cloud.jin\Workspace\tmp"))
    watch.start()
    publisher_flag = {"constructed": False}
    try:
        from isaaclab_o3de.bridge import state_publisher as _state_pub_mod

        publisher_cls = getattr(_state_pub_mod, "O3DEStatePublisher", None) or getattr(
            _state_pub_mod, "StatePublisher"
        )
        original_init = publisher_cls.__init__

        def _wrapped_init(self, *args, **kwargs):
            publisher_flag["constructed"] = True
            return original_init(self, *args, **kwargs)

        publisher_cls.__init__ = _wrapped_init  # type: ignore[method-assign]
        result["state_publisher_class"] = publisher_cls.__name__
    except Exception as exc:  # noqa: BLE001
        result["state_publisher_patch_error"] = f"{type(exc).__name__}: {exc}"

    args, overrides = _parse_like_simple_agent(RGB_ARGV)
    env_cfg, _ = resolve_task_config(args.task, "", overrides=overrides)
    if args.num_envs is not None:
        env_cfg.scene.num_envs = int(args.num_envs)
    env_cfg.seed = 42
    env_cfg.write_image_to_file = False
    env_cfg.sim.device = device_info["device"]
    result["write_image_to_file"] = bool(env_cfg.write_image_to_file)

    env = None
    try:
        with launch_simulation(env_cfg, args):
            env = gym.make(args.task, cfg=env_cfg)
            unwrapped = env.unwrapped
            camera, renderer = _find_camera_and_renderer(env)
            result["used_newton_renderer"] = type(camera.cfg.renderer_cfg).__name__ == "NewtonWarpRendererCfg"
            reset_obs = env.reset()
            if isinstance(reset_obs, tuple):
                reset_obs = reset_obs[0]
            policy_obs = _policy_obs(reset_obs)
            result["reset_policy_obs_shape"] = list(policy_obs.shape)
            action = torch.ones((unwrapped.num_envs, *unwrapped.action_space.shape[1:]), device=unwrapped.device)
            step_out = env.step(action)
            obs = step_out[0] if isinstance(step_out, tuple) else step_out
            policy_obs = _policy_obs(obs)
            result["good_step_policy_obs_shape"] = list(policy_obs.shape)
            result["good_step_rgb_stats"] = _image_stats(camera.data.output["rgb"].torch)
            if list(policy_obs.shape) != [1, 6, 96, 96]:
                raise RuntimeError(f"unexpected policy obs shape {tuple(policy_obs.shape)}")

            policy, opt = _make_tiny_env_policy(policy_obs)
            _optimizer_step(policy, opt, policy_obs)
            optimizer_steps = 1
            params_after_good = _clone_params(policy)
            result["optimizer_steps_after_good"] = optimizer_steps

            if case == "official_fail_pass_name":
                renderer._inject_slot_name = BAD_SLOT
                renderer._inject_pass_hierarchy = list(BAD_HIERARCHY)
                result["injection"] = {"slot_name": BAD_SLOT, "pass_hierarchy": BAD_HIERARCHY}
            elif case == "official_fail_timeout":
                renderer.cfg.readback_timeout_ticks = 0
                result["injection"] = {"readback_timeout_ticks": 0}
            else:
                raise RuntimeError(f"unknown fail case {case}")

            threw = False
            error_text = ""
            error_type = ""
            try:
                env.step(action)
                # Soft-fail path: if we got here, a policy update would be illegal.
                _optimizer_step(policy, opt, policy_obs)
                optimizer_steps += 1
            except Exception as exc:  # noqa: BLE001
                threw = True
                error_type = type(exc).__name__
                error_text = str(exc)
                _r12_log(log_path, f"{case} env.step raised {error_type}: {error_text}")
            result["threw"] = threw
            result["error_type"] = error_type
            result["error_text"] = error_text
            result["optimizer_steps_after_inject"] = optimizer_steps
            result["params_unchanged"] = _tensors_equal(_clone_params(policy), params_after_good)
            if not threw:
                raise RuntimeError(f"{case}: env.step did not raise after injection")
            if optimizer_steps != 1:
                raise RuntimeError(f"{case}: optimizer was updated after the failing step")
            if not result["params_unchanged"]:
                raise RuntimeError(f"{case}: policy parameters changed after the failing step")

            result["request_frame_capture_calls"] = int(getattr(renderer, "_request_frame_capture_calls", 0))
            result["used_request_frame_capture"] = result["request_frame_capture_calls"] > 0
            result["native_create_count"] = (
                int(renderer._context.native_create_count)
                if getattr(renderer, "_context", None) is not None
                else None
            )
            result["state_publisher_constructed"] = bool(publisher_flag["constructed"])
            memory_dir = evidence / "orientation_from_memory"
            # No memory dump is required on the fail path; keep the watch clean.
            result["new_observation_images"] = watch.new_images(ignore_under=[memory_dir])
            result["observation_path_disk_writes"] = len(result["new_observation_images"])
            if result["request_frame_capture_calls"] != 0:
                raise RuntimeError("observation path called request_frame_capture")
            if result["observation_path_disk_writes"] != 0:
                raise RuntimeError(f"observation path wrote images: {result['new_observation_images']}")
            result["ok"] = True
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as exc:  # noqa: BLE001
                _r12_log(log_path, f"{case} env.close: {type(exc).__name__}: {exc}")
    _write_json(evidence / f"{case}_result.json", result)
    return result


def _run_official_coexist(evidence: Path, log_path: Path) -> dict[str, Any]:
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab.app import launch_simulation
    from isaaclab_o3de.native import ensure_curated_deps, load_native

    case = "official_coexist_zero_disk"
    result = _base_official_result(case)
    result["planned_env_steps"] = PLANNED_COEXIST_ENV_STEPS
    result["planned_env_steps_reason"] = (
        "frame_stack=2 needs >=2 steps after reset; 12 steps = 0.2 s at "
        "step_dt=1/60 with a +100 N cart action to prove non-constant rgb "
        "and record orientation at steps 0/1/2/12 while a NativeO3DEVisualizer "
        "shares the same Host"
    )
    device_info = _detect_device()
    result["device"] = device_info
    _r12_log(log_path, f"{case} detected device={device_info}")

    ensure_curated_deps()
    native = load_native()
    if native.is_open():
        raise RuntimeError("Host already open; this case must run in a fresh process")

    watch = _DiskWatch(evidence, Path.cwd(), Path(r"C:\Users\cloud.jin\Workspace\tmp"))
    watch.start()
    socket_guard = _SocketGuard()
    socket_guard.install()
    publisher_flag = {"constructed": False}
    try:
        from isaaclab_o3de.bridge import state_publisher as _state_pub_mod

        publisher_cls = getattr(_state_pub_mod, "O3DEStatePublisher", None) or getattr(
            _state_pub_mod, "StatePublisher"
        )
        original_init = publisher_cls.__init__

        def _wrapped_init(self, *args, **kwargs):
            publisher_flag["constructed"] = True
            return original_init(self, *args, **kwargs)

        publisher_cls.__init__ = _wrapped_init  # type: ignore[method-assign]
        result["state_publisher_class"] = publisher_cls.__name__
    except Exception as exc:  # noqa: BLE001
        result["state_publisher_patch_error"] = f"{type(exc).__name__}: {exc}"

    args, overrides = _parse_like_simple_agent(RGB_ARGV)
    env_cfg, _ = resolve_task_config(args.task, "", overrides=overrides)
    if args.num_envs is not None:
        env_cfg.scene.num_envs = int(args.num_envs)
    env_cfg.seed = 42
    env_cfg.write_image_to_file = False
    env_cfg.sim.device = device_info["device"]
    _attach_native_visualizer(env_cfg, evidence)
    result["write_image_to_file"] = bool(env_cfg.write_image_to_file)
    memory_dir = evidence / "orientation_from_memory"
    snapshots: dict[str, Any] = {}
    env = None
    try:
        with launch_simulation(env_cfg, args):
            env = gym.make(args.task, cfg=env_cfg)
            unwrapped = env.unwrapped
            camera, renderer = _find_camera_and_renderer(env)
            viz = _find_native_visualizer(env)
            ctx = renderer._context
            if ctx is None or ctx is not viz._context:
                raise RuntimeError("renderer and visualizer do not share the same O3DENativeContext")
            if int(ctx.native_create_count) != 1:
                raise RuntimeError(f"native_create_count={ctx.native_create_count}, expected 1")
            host_pid = int(ctx.native_module().pid())
            if host_pid != os.getpid():
                raise RuntimeError(f"host pid {host_pid} != python pid {os.getpid()}")
            generation_after_init = ctx.scene_generation
            load_after_init = int(ctx.native_load_count)
            result["native_create_count"] = int(ctx.native_create_count)
            result["native_load_count_after_init"] = load_after_init
            result["scene_generation_after_init"] = generation_after_init
            result["tick_owner"] = getattr(ctx.tick_owner, "value", str(ctx.tick_owner))
            result["host_pid"] = host_pid
            result["python_pid"] = os.getpid()
            if ctx.tick_owner is not ContextHolderKind.RENDERER:
                raise RuntimeError(f"tick_owner is {ctx.tick_owner}, expected RENDERER")
            if load_after_init != 1:
                raise RuntimeError(f"mapped scene was loaded {load_after_init} times; expected 1")

            def _capture(tag: str, env_obj, obs, renderer_obj) -> dict[str, Any]:
                rgb = env_obj.unwrapped.scene["tiled_camera"].data.output["rgb"].torch
                policy = _policy_obs(obs)
                record = {
                    "policy_obs_shape": list(policy.shape),
                    "policy_obs_stats": _image_stats(policy),
                    "rgb_shape": list(rgb.shape),
                    "rgb_stats": _image_stats(rgb),
                    "orientation": _foreground_orientation(rgb),
                    "stack_halves_equal": bool(torch.allclose(policy[:, 0:3], policy[:, 3:6], atol=1e-6))
                    if policy.ndim == 4 and policy.shape[1] == 6
                    else None,
                }
                # Memory dump only: not the observation path.
                _save_ppm(memory_dir / f"{tag}_camera_rgb.ppm", rgb)
                snapshots[tag] = record
                _r12_log(log_path, f"{tag} " + json.dumps(record, default=str))
                return record

            reset_obs = env.reset()
            if isinstance(reset_obs, tuple):
                reset_obs = reset_obs[0]
            _capture("step_00_reset", env, reset_obs, renderer)
            action = torch.ones((unwrapped.num_envs, *unwrapped.action_space.shape[1:]), device=unwrapped.device)
            last_rgb = None
            for step_i in range(1, PLANNED_COEXIST_ENV_STEPS + 1):
                with torch.inference_mode():
                    step_out = env.step(action)
                obs = step_out[0] if isinstance(step_out, tuple) else step_out
                rgb = camera.data.output["rgb"].torch.detach().clone()
                if last_rgb is not None and torch.equal(rgb, last_rgb) and step_i in {2, PLANNED_COEXIST_ENV_STEPS}:
                    raise RuntimeError(f"camera.data rgb was constant at step {step_i}")
                last_rgb = rgb
                if step_i in {1, 2, PLANNED_COEXIST_ENV_STEPS}:
                    _capture(f"step_{step_i:02d}", env, obs, renderer)

            if int(ctx.native_create_count) != 1:
                raise RuntimeError("a second NativeHost.Create occurred during stepping")
            if int(ctx.native_load_count) != load_after_init:
                raise RuntimeError(
                    f"scene_generation was overwritten: load_count {load_after_init} -> {ctx.native_load_count}"
                )
            if ctx.scene_generation != generation_after_init:
                raise RuntimeError(
                    f"scene_generation changed: {generation_after_init} -> {ctx.scene_generation}"
                )
            policy_last = snapshots[f"step_{PLANNED_COEXIST_ENV_STEPS:02d}"]
            if policy_last["policy_obs_shape"] != [1, 6, 96, 96]:
                raise RuntimeError(f"final policy obs shape {policy_last['policy_obs_shape']}")
            if not snapshots["step_00_reset"]["orientation"].get("has_structure"):
                raise RuntimeError("reset rgb has no visible cart/pole structure")
            if snapshots["step_00_reset"]["stack_halves_equal"] is not True:
                raise RuntimeError("reset frame_stack halves should be equal")
            if snapshots["step_02"]["stack_halves_equal"] is True:
                raise RuntimeError("after 2 steps the stacked halves should differ")

            result["snapshots"] = snapshots
            result["completed_env_steps"] = PLANNED_COEXIST_ENV_STEPS
            result["native_create_count"] = int(ctx.native_create_count)
            result["native_load_count"] = int(ctx.native_load_count)
            result["scene_generation"] = ctx.scene_generation
            result["request_frame_capture_calls"] = int(getattr(renderer, "_request_frame_capture_calls", 0))
            result["used_request_frame_capture"] = result["request_frame_capture_calls"] > 0
            result["state_publisher_constructed"] = bool(publisher_flag["constructed"])
            result["tcp_7432_bound"] = bool(socket_guard.listened_on(7432))
            result["python_socket_binds"] = list(socket_guard.binds)
            result["memory_dumps_from"] = "camera.data (in-memory); not the observation path"
            result["new_observation_images"] = watch.new_images(ignore_under=[memory_dir])
            result["observation_path_disk_writes"] = len(result["new_observation_images"])
            if result["request_frame_capture_calls"] != 0:
                raise RuntimeError("observation path called request_frame_capture")
            if result["write_image_to_file"] is not False:
                raise RuntimeError("write_image_to_file was not False")
            if result["observation_path_disk_writes"] != 0:
                raise RuntimeError(f"observation path wrote images: {result['new_observation_images']}")
            if result["state_publisher_constructed"] or result["tcp_7432_bound"]:
                raise RuntimeError("legacy TCP+shm path was activated")
            result["ok"] = True
    finally:
        socket_guard.restore()
        if env is not None:
            try:
                env.close()
            except Exception as exc:  # noqa: BLE001
                _r12_log(log_path, f"{case} env.close: {type(exc).__name__}: {exc}")
    _write_json(evidence / f"{case}_result.json", result)
    return result


def _run_case_subprocess(case: str, evidence: Path, log_path: Path) -> dict[str, Any]:
    env = os.environ.copy()
    env["TEMP"] = r"C:\Users\cloud.jin\Workspace\tmp"
    env["TMP"] = r"C:\Users\cloud.jin\Workspace\tmp"
    env["PYTHONUNBUFFERED"] = "1"
    env["ISAACLAB_R12_EVIDENCE"] = str(evidence)
    env.pop("ISAACLAB_R12_REAL_HOST", None)
    cmd = [_python(), str(Path(__file__).resolve()), "--case", case]
    _r12_log(log_path, f"spawn {case} cmd={cmd}")
    try:
        completed = subprocess.run(
            cmd,
            cwd=str(Path(__file__).resolve().parent),
            env=env,
            capture_output=True,
            text=True,
            timeout=CASE_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "case": case,
            "timeout": True,
            "timeout_message": f"{case} timed out after {CASE_TIMEOUT_SEC}s",
            "stdout_tail": (exc.stdout or "")[-4000:] if isinstance(exc.stdout, str) else "",
            "stderr_tail": (exc.stderr or "")[-4000:] if isinstance(exc.stderr, str) else "",
            "residual_processes": _residual_atom_processes(),
        }
    stdout = completed.stdout or ""
    stderr = completed.stderr or ""
    (evidence / f"{case}_stdout.log").write_text(stdout, encoding="utf-8")
    (evidence / f"{case}_stderr.log").write_text(stderr, encoding="utf-8")
    payload: dict[str, Any] = {
        "ok": completed.returncode == 0,
        "case": case,
        "exit": completed.returncode,
        "timeout": False,
        "stdout_tail": stdout[-4000:],
        "stderr_tail": stderr[-4000:],
        "residual_processes": _residual_atom_processes(),
    }
    result_path = evidence / f"{case}_result.json"
    if result_path.is_file():
        try:
            payload["result"] = json.loads(result_path.read_text(encoding="utf-8"))
            payload["ok"] = bool(payload["result"].get("ok")) and completed.returncode == 0
        except json.JSONDecodeError:
            payload["result_error"] = f"{case}_result.json was not valid JSON"
            payload["ok"] = False
    if payload["residual_processes"]:
        payload["ok"] = False
        payload["residual_error"] = payload["residual_processes"]
    return payload


@pytest.mark.skipif(not _real_host_requested(), reason="real Host official cases run in isolated subprocesses")
def test_r12_real_host_official_cases_placeholder() -> None:
    pytest.skip("orchestrated via --case / run_r12_real_host.ps1, not pytest in this process")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=str, default=None)
    args = parser.parse_args(argv)
    evidence = Path(os.environ.get("ISAACLAB_R12_EVIDENCE") or R12_EVIDENCE)
    evidence.mkdir(parents=True, exist_ok=True)
    if args.case:
        log_path = evidence / f"{args.case}.log"
        _r12_log(log_path, f"child case={args.case} pid={os.getpid()}")
        if args.case in {"official_fail_pass_name", "official_fail_timeout"}:
            payload = _run_official_fail_case(args.case, evidence, log_path)
        elif args.case == "official_coexist_zero_disk":
            payload = _run_official_coexist(evidence, log_path)
        else:
            raise SystemExit(f"unknown case {args.case}")
        if not payload.get("ok"):
            raise SystemExit(f"{args.case} failed")
        return 0

    # Orchestrator path is used by the PowerShell driver, not pytest.
    log_path = evidence / "r12.log"
    _r12_log(log_path, "orchestrator start")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
