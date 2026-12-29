"""R08 / PTC-35 author-side probe: NativeO3DEVisualizer hangs on O3DENativeContext.

Gates:
1. Viewport-only path: load mapped scene, update_transforms, Tick display.
   No training offscreen camera, no Camera.data writes, no request_frame_capture,
   no TCP listener / pose shm, no IsaacLabBridgeSystemComponent reactivation.
2. Repeated close() is idempotent and the process stays alive (no second refcount drop).
3. Viewport + renderer-role share one O3DENativeContext: no second NativeHost.Create,
   scene_generation is not overwritten, viewport does not rewrite training-camera state.
   Both arrival orders are covered, each in its own process.
4. Existing non-Host unit tests under source/isaaclab_o3de/test/ (kitless) do not regress.

Multi-session cases are process-isolated and run serially. Same-process Close() then
Create()/acquire() is forbidden (known 0xC0000005). A second Atom Host is forbidden.
Tests only call tick() / tick_if_idle() (never env.step / sim.step). The window is not
an observation source. N02 resource-release gap remains OPEN. Default path is windowed.

This file does not modify native_context.py, o3de, wrench_composer, or any R10 file.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import PropertyMock, patch

import numpy as np
import warp as wp

# Make the isaaclab_o3de package importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaaclab.scene_data import SceneDataBackend, SceneDataFormat, SceneDataProvider
from isaaclab.visualizers.visualizer_cfg import PerspectiveCameraCfg, VisualizerCfg
from isaaclab_o3de.native import DEFAULT_ENGINE, DEFAULT_PROJECT, PROFILE_BIN
from isaaclab_o3de.native.provider import NativeSceneBinding
from isaaclab_o3de.native_context import (
    ContextHolderKind,
    ContextState,
    ContextTopology,
    O3DENativeContext,
)
from isaaclab_o3de.visualizers.native_visualizer import NativeO3DEVisualizer
from isaaclab_o3de.visualizers.o3de_visualizer_cfg import O3DEBackendCfg
from test_r01_offscreen_readback import (  # noqa: E402
    ENGINE,
    OFFSCREEN_HEIGHT,
    OFFSCREEN_WIDTH,
    PROJECT,
    _log,
    _wait_for_rtt_compiled,
)
from test_r02_camera_pose_cartpole import (  # noqa: E402
    CAMERA_POS,
    CAMERA_QUAT_W_WORLD,
    CARTPOLE_PRODUCT,
    MAPPING_JSON,
    VISUALS,
)

EVIDENCE = Path(r"C:\Users\cloud.jin\Workspace\tmp\r08_native_visualizer_context_20261127")
VIEW_ID = 1
STARTUP_TICKS = 60
SCENE_TICK_BUDGET = 90
CASE_TIMEOUT_SEC = 900
PYTHON = Path(r"C:\Users\cloud.jin\Workspace\IsaacLab\.venv\Scripts\python.exe")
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
    "test_robot_mapping.py",
    "test_scene_manifest.py",
    "test_state_publisher.py",
    "test_terrain_seed.py",
    "test_transport.py",
]
CARTPOLE_PATHS = ("/cartpole/cart", "/cartpole/pole", "/cartpole/slider")
NOMINAL_LINKS = {
    "/cartpole/cart": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    "/cartpole/pole": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    "/cartpole/slider": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _python() -> str:
    return str(PYTHON if PYTHON.is_file() else sys.executable)


def _host_kwargs(log_path: Path) -> dict[str, Any]:
    return {
        "engine_path": str(ENGINE),
        "project_path": str(PROJECT),
        "profile_bin_path": str(PROFILE_BIN),
        "log_path": str(log_path.parent / "o3de_logs"),
    }


def _cartpole_objects() -> list[dict[str, Any]]:
    if not MAPPING_JSON.is_file():
        raise RuntimeError(f"Cartpole mapping is missing: {MAPPING_JSON}")
    mapping = json.loads(MAPPING_JSON.read_text(encoding="utf-8"))
    if mapping.get("scene_id") != "cartpole":
        raise RuntimeError(f"unexpected mapping scene_id: {mapping.get('scene_id')}")
    objects = []
    for name, path in (("cart", "/cartpole/cart"), ("pole", "/cartpole/pole"), ("slider", "/cartpole/slider")):
        objects.append(
            {
                "path": path,
                "visuals": [
                    {
                        "product": CARTPOLE_PRODUCT,
                        "position": VISUALS[name]["position"],
                        "quaternion": [0.0, 0.0, 0.0, 1.0],
                        "scale": VISUALS[name]["scale"],
                    }
                ],
            }
        )
    return objects


class CartpoleCpuBackend(SceneDataBackend):
    """CPU publication of the Cartpole mapped paths; not a physics backend."""

    def __init__(self, poses: dict[str, list[float]] | None = None) -> None:
        self.paths = list(CARTPOLE_PATHS)
        by_path = dict(NOMINAL_LINKS)
        if poses:
            by_path.update(poses)
        self.publication = SceneDataFormat.Transform()
        self.publication.transforms = wp.array(
            [by_path[path] for path in self.paths], dtype=wp.transformf, device="cpu"
        )
        self.transforms_timestamp = 1

    @property
    def transforms(self):
        return self.publication

    @property
    def transform_count(self) -> int:
        return len(self.paths)

    @property
    def transform_paths(self) -> list[str]:
        return list(self.paths)


def _make_sim(backend: CartpoleCpuBackend | None = None) -> tuple[SimpleNamespace, SceneDataProvider, CartpoleCpuBackend]:
    backend = backend or CartpoleCpuBackend()
    provider = SceneDataProvider(backend)
    sim = SimpleNamespace(get_scene_data_provider=lambda: provider)
    return sim, provider, backend


def _make_visualizer(*, log_path: Path) -> NativeO3DEVisualizer:
    cfg = VisualizerCfg(
        backend=O3DEBackendCfg(
            mode="native",
            native_objects=_cartpole_objects(),
            o3de_project_path=str(PROJECT),
            native_log_path=str(log_path.parent / "o3de_logs"),
            native_disable_remote_console=True,
        )
    )
    return NativeO3DEVisualizer(cfg)


def _scene_descriptor() -> str:
    provider = SceneDataProvider(CartpoleCpuBackend())
    return NativeSceneBinding(provider, _cartpole_objects()).scene_descriptor


class _NativeProbe:
    """Record selected NativeHost / Context entry points without changing behavior."""

    WATCHED = (
        "create",
        "close",
        "create_offscreen_view",
        "destroy_offscreen_view",
        "set_offscreen_camera_pose",
        "set_offscreen_camera_projection",
        "request_frame_capture",
        "submit_offscreen_readback",
    )

    def __init__(self, native: Any) -> None:
        self.counts: dict[str, int] = {name: 0 for name in self.WATCHED}
        self.events: list[str] = []
        for name in self.WATCHED:
            if not hasattr(native, name):
                continue
            original = getattr(native, name)

            def _wrapper(*args: Any, _name: str = name, _original=original, **kwargs: Any) -> Any:
                self.counts[_name] += 1
                self.events.append(_name)
                return _original(*args, **kwargs)

            setattr(native, name, _wrapper)


class _SocketGuard:
    """Record Python-level bind/listen. C++ WinSock used by the Host is not intercepted."""

    def __init__(self) -> None:
        self.binds: list[Any] = []
        self.listens: int = 0
        self._original = socket.socket

    def install(self) -> None:
        guard = self
        original = self._original

        class _GuardedSocket(original):  # type: ignore[valid-type,misc]
            def bind(self, address):  # noqa: ANN001
                guard.binds.append(address)
                return super().bind(address)

            def listen(self, *args, **kwargs):  # noqa: ANN002, ANN003
                guard.listens += 1
                return super().listen(*args, **kwargs)

        socket.socket = _GuardedSocket  # type: ignore[misc]

    def restore(self) -> None:
        socket.socket = self._original  # type: ignore[misc]


def _assert_single_host(ctx: O3DENativeContext) -> dict[str, Any]:
    native = ctx.native_module()
    if not native.is_open():
        raise RuntimeError("host is not open")
    host_pid = int(native.pid())
    if host_pid != os.getpid():
        raise RuntimeError(f"host pid {host_pid} != python pid {os.getpid()}")
    return {"host_pid": host_pid, "python_pid": os.getpid(), "is_open": True}


def _startup_ticks(ctx: O3DENativeContext, log_path: Path) -> None:
    ticks_before = int(ctx.native_module().tick_count())
    for _ in range(STARTUP_TICKS):
        ctx.tick()
    _log(
        log_path,
        f"startup ticks_before={ticks_before} tick_count={ctx.native_module().tick_count()} "
        f"scene_ready={ctx.native_module().scene_ready()} state={ctx.state.value} "
        f"window={int(ctx.native_module().window_handle() or 0):#x}",
    )
    if int(ctx.native_module().tick_count()) < 1:
        raise RuntimeError("Tick did not advance")


def _snapshot_training_camera(native: Any, view_id: int) -> dict[str, Any]:
    pose = native.set_offscreen_camera_pose(view_id, np.array(CAMERA_POS, dtype=np.float32), np.array(CAMERA_QUAT_W_WORLD, dtype=np.float32))
    return {"pose": pose, "view_id": int(view_id)}


def test_viewport_only(log_path: Path) -> dict[str, Any]:
    """Gate 1 + 2: viewport-only walkthrough and idempotent repeated close()."""
    _log(log_path, "viewport-only session start")
    result: dict[str, Any] = {
        "ok": False,
        "n02_resource_release_gap_open": True,
        "used_env_step": False,
        "used_sim_step": False,
        "used_request_frame_capture": False,
        "created_training_offscreen_camera": False,
        "wrote_camera_data": False,
        "tcp_listen": False,
        "python_socket_binds": [],
        "headless": False,
        "window_is_observation_source": False,
        "process_survived_repeated_close": False,
    }
    from isaaclab_o3de.native import load_native

    native = load_native()
    if native.is_open():
        raise RuntimeError("Host already open; this case must run in a fresh process")
    probe = _NativeProbe(native)
    socket_guard = _SocketGuard()
    socket_guard.install()
    viz: NativeO3DEVisualizer | None = None
    try:
        sim, _provider, backend = _make_sim()
        viz = _make_visualizer(log_path=log_path)
        with patch.object(SceneDataProvider, "num_envs", new_callable=PropertyMock, return_value=0):
            viz.initialize(sim, cameras=[PerspectiveCameraCfg()])
        ctx = O3DENativeContext.instance()
        if ctx is None:
            raise RuntimeError("visualizer did not acquire O3DENativeContext")
        result["host"] = _assert_single_host(ctx)
        result["native_create_count"] = int(ctx.native_create_count)
        result["topology"] = ctx.topology.value
        result["tick_owner"] = None if ctx.tick_owner is None else ctx.tick_owner.value
        result["refcount"] = int(ctx.refcount)
        result["generation"] = int(ctx.scene_generation or 0)
        result["native_load_count"] = int(ctx.native_load_count)
        if ctx.native_create_count != 1 or probe.counts["create"] != 1:
            raise RuntimeError(
                f"expected a single Create, create_count={ctx.native_create_count} probe={probe.counts['create']}"
            )
        if ctx.topology is not ContextTopology.VISUALIZER_ONLY:
            raise RuntimeError(f"expected visualizer_only, got {ctx.topology.value}")
        if ctx.tick_owner is not ContextHolderKind.VISUALIZER:
            raise RuntimeError(f"expected tick_owner=visualizer, got {ctx.tick_owner}")
        if ctx.native_load_count != 1 or ctx.scene_generation is None:
            raise RuntimeError("mapped scene was not bound")
        if viz.current_image_view is not None:
            result["wrote_camera_data"] = True
            raise RuntimeError("viewport-only mode must not create an image view / Camera.data path")
        if viz.render_tiled_rgba_array() is not None or viz.render_tiled_rgb_array() is not None:
            result["wrote_camera_data"] = True
            raise RuntimeError("viewport-only mode filled a tiled camera image")
        if not viz.is_running():
            raise RuntimeError("visualizer is not running after initialize")
        before = backend.publication.transforms.numpy().copy()
        viz.step(0.01)
        np.testing.assert_array_equal(backend.publication.transforms.numpy(), before)
        if viz.last_submit is None or int(viz.last_submit.get("accepted_count", -1)) != 3:
            raise RuntimeError(f"update_transforms did not accept the mapped batch: {viz.last_submit}")
        if viz.last_tick is None:
            raise RuntimeError("tick_if_idle did not produce a tick receipt")
        if int(viz.last_tick["last_applied_frame_id"]) != 0 or int(viz.last_tick["applied_count"]) != 3:
            raise RuntimeError(f"tick did not apply the submitted frame: {viz.last_tick}")
        result["last_submit"] = dict(viz.last_submit)
        result["last_tick"] = dict(viz.last_tick)
        result["window_handle"] = int(ctx.native_module().window_handle() or 0)
        result["scene_info_generation"] = int(viz.scene_info["generation"])
        if probe.counts["create_offscreen_view"] or probe.counts["destroy_offscreen_view"]:
            result["created_training_offscreen_camera"] = True
            raise RuntimeError(f"viewport-only created or destroyed an offscreen view: {probe.counts}")
        if ctx._offscreen_views:
            result["created_training_offscreen_camera"] = True
            raise RuntimeError(f"context registered offscreen views in viewport-only: {ctx._offscreen_views}")
        if probe.counts["request_frame_capture"] or probe.counts["submit_offscreen_readback"]:
            result["used_request_frame_capture"] = True
            raise RuntimeError(f"viewport-only used capture APIs: {probe.counts}")
        if probe.counts["set_offscreen_camera_pose"] or probe.counts["set_offscreen_camera_projection"]:
            raise RuntimeError(f"viewport-only rewrote an offscreen camera: {probe.counts}")
        if socket_guard.listens:
            result["tcp_listen"] = True
            raise RuntimeError(f"Python-level TCP listen during viewport-only: binds={socket_guard.binds}")
        result["python_socket_binds"] = [str(b) for b in socket_guard.binds]
        result["probe_after_step"] = dict(probe.counts)

        # Repeated close must be safe, drop the lease only once, and leave the process alive.
        viz.close()
        viz.close()
        result["process_survived_repeated_close"] = True
        result["pid_after_close"] = os.getpid()
        if viz.is_running():
            raise RuntimeError("visualizer still reports running after close")
        if ctx.state is not ContextState.CLOSED:
            raise RuntimeError(f"expected CLOSED after last holder close, got {ctx.state.value}")
        if ctx.refcount != 0:
            raise RuntimeError(f"refcount after repeated close is {ctx.refcount}, expected 0")
        if probe.counts["close"] != 1:
            raise RuntimeError(f"NativeHost.close called {probe.counts['close']} times; expected 1")
        if native.is_open():
            raise RuntimeError("host still open after last holder close")
        try:
            viz.step(0.01)
        except RuntimeError as exc:
            result["step_after_close"] = str(exc)
        else:
            raise RuntimeError("step after close must fail")
        result["ok"] = True
        result["probe"] = dict(probe.counts)
        _log(log_path, "viewport-only " + json.dumps({k: result[k] for k in ("ok", "native_create_count", "generation", "probe")}, default=str))
        return result
    finally:
        socket_guard.restore()
        if viz is not None:
            try:
                viz.close()
            except Exception as exc:  # noqa: BLE001
                _log(log_path, f"viewport-only final close: {exc}")


def _run_shared_session(first: str, log_path: Path) -> dict[str, Any]:
    """Gate 3: viewport + renderer-role share one Context. ``first`` is visualizer|renderer."""
    _log(log_path, f"shared session first={first}")
    result: dict[str, Any] = {
        "ok": False,
        "arrival": first,
        "n02_resource_release_gap_open": True,
        "used_env_step": False,
        "used_sim_step": False,
        "used_request_frame_capture": False,
        "second_create_calls": 0,
        "generation_overwritten": False,
        "training_camera_rewritten_by_visualizer": False,
        "headless": False,
        "window_is_observation_source": False,
    }
    from isaaclab_o3de.native import load_native

    native = load_native()
    if native.is_open():
        raise RuntimeError("Host already open; this case must run in a fresh process")
    probe = _NativeProbe(native)
    socket_guard = _SocketGuard()
    socket_guard.install()
    renderer_lease = None
    viz: NativeO3DEVisualizer | None = None
    ctx: O3DENativeContext | None = None
    try:
        descriptor = _scene_descriptor()
        if first == "renderer":
            renderer_lease = O3DENativeContext.acquire_lease(
                holder=ContextHolderKind.RENDERER,
                allow_create_host=True,
                **_host_kwargs(log_path),
            )
            ctx = renderer_lease.context
            if ctx.native_create_count != 1 or probe.counts["create"] != 1:
                raise RuntimeError(f"first renderer Create failed: count={ctx.native_create_count} probe={probe.counts}")
            _startup_ticks(ctx, log_path)
            generation = ctx.load_mapped_scene(descriptor)
            for _ in range(SCENE_TICK_BUDGET):
                info = json.loads(ctx.native_module().get_mapped_scene())
                if info["generation"] == generation and all(
                    v["model_ready"] for o in info["objects"] for v in o["visuals"]
                ):
                    break
                ctx.tick()
            else:
                raise TimeoutError("renderer-first mapped models did not become ready")
            ctx.create_offscreen_view(VIEW_ID, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
            compiled = _wait_for_rtt_compiled(ctx.native_module(), log_path)
            training_before = _snapshot_training_camera(ctx.native_module(), VIEW_ID)
            create_after_renderer = int(probe.counts["create"])
            pose_after_renderer = int(probe.counts["set_offscreen_camera_pose"])
            proj_after_renderer = int(probe.counts["set_offscreen_camera_projection"])
            offscreen_after_renderer = int(probe.counts["create_offscreen_view"])
            load_after_renderer = int(ctx.native_load_count)
            generation_after_renderer = int(ctx.scene_generation or 0)
            sim, _provider, backend = _make_sim()
            viz = _make_visualizer(log_path=log_path)
            with patch.object(SceneDataProvider, "num_envs", new_callable=PropertyMock, return_value=0):
                viz.initialize(sim, cameras=[PerspectiveCameraCfg()])
            if ctx is not O3DENativeContext.instance() or ctx is not viz._context:
                raise RuntimeError("visualizer did not attach the existing Context instance")
            if probe.counts["create"] != create_after_renderer or ctx.native_create_count != 1:
                result["second_create_calls"] = probe.counts["create"] - create_after_renderer
                raise RuntimeError(f"visualizer triggered a second Create: {probe.counts} ctx={ctx.native_create_count}")
            if ctx.native_load_count != load_after_renderer:
                result["generation_overwritten"] = True
                raise RuntimeError(f"visualizer re-loaded the scene: load_count {load_after_renderer} -> {ctx.native_load_count}")
            if int(ctx.scene_generation or 0) != generation_after_renderer or int(viz.generation or 0) != generation_after_renderer:
                result["generation_overwritten"] = True
                raise RuntimeError("scene_generation was overwritten when the visualizer attached")
            if ctx.topology is not ContextTopology.COEXISTENCE:
                raise RuntimeError(f"expected coexistence, got {ctx.topology.value}")
            if ctx.tick_owner is not ContextHolderKind.RENDERER:
                raise RuntimeError(f"expected tick_owner=renderer, got {ctx.tick_owner}")
            if ctx.refcount != 2:
                raise RuntimeError(f"expected refcount=2, got {ctx.refcount}")
            if VIEW_ID not in ctx._offscreen_views:
                raise RuntimeError("training offscreen view disappeared after visualizer attach")
            if viz.current_image_view is not None:
                raise RuntimeError("attached visualizer filled Camera.data / image view")
            before = backend.publication.transforms.numpy().copy()
            viz.step(0.01)
            np.testing.assert_array_equal(backend.publication.transforms.numpy(), before)
            if probe.counts["create_offscreen_view"] != offscreen_after_renderer:
                result["training_camera_rewritten_by_visualizer"] = True
                raise RuntimeError("visualizer created an offscreen view")
            if probe.counts["destroy_offscreen_view"]:
                result["training_camera_rewritten_by_visualizer"] = True
                raise RuntimeError("visualizer destroyed the training offscreen view")
            if probe.counts["set_offscreen_camera_pose"] != pose_after_renderer or probe.counts["set_offscreen_camera_projection"] != proj_after_renderer:
                result["training_camera_rewritten_by_visualizer"] = True
                raise RuntimeError(f"visualizer rewrote training camera pose/projection: {probe.counts}")
            if probe.counts["request_frame_capture"]:
                result["used_request_frame_capture"] = True
                raise RuntimeError("visualizer called request_frame_capture")
            training_after = _snapshot_training_camera(ctx.native_module(), VIEW_ID)
            result["training_camera_before"] = training_before
            result["training_camera_after"] = training_after
            result["rtt_color_size"] = {
                "width": compiled["color"]["width"],
                "height": compiled["color"]["height"],
            }
            result["generation"] = generation_after_renderer
            result["native_load_count"] = ctx.native_load_count
            result["native_create_count"] = ctx.native_create_count
        elif first == "visualizer":
            sim, _provider, backend = _make_sim()
            viz = _make_visualizer(log_path=log_path)
            with patch.object(SceneDataProvider, "num_envs", new_callable=PropertyMock, return_value=0):
                viz.initialize(sim, cameras=[PerspectiveCameraCfg()])
            ctx = O3DENativeContext.instance()
            if ctx is None:
                raise RuntimeError("visualizer did not acquire a Context")
            if ctx.native_create_count != 1 or probe.counts["create"] != 1:
                raise RuntimeError("visualizer-first Create count is not 1")
            if ctx.topology is not ContextTopology.VISUALIZER_ONLY:
                raise RuntimeError(f"expected visualizer_only before renderer, got {ctx.topology.value}")
            generation_after_viz = int(ctx.scene_generation or 0)
            load_after_viz = int(ctx.native_load_count)
            create_after_viz = int(probe.counts["create"])
            before = backend.publication.transforms.numpy().copy()
            viz.step(0.01)
            np.testing.assert_array_equal(backend.publication.transforms.numpy(), before)
            renderer_lease = O3DENativeContext.acquire_lease(
                holder=ContextHolderKind.RENDERER,
                allow_create_host=False,
                **_host_kwargs(log_path),
            )
            if renderer_lease.context is not ctx or ctx is not viz._context:
                raise RuntimeError("renderer did not attach the visualizer Context")
            if probe.counts["create"] != create_after_viz or ctx.native_create_count != 1:
                result["second_create_calls"] = probe.counts["create"] - create_after_viz
                raise RuntimeError("renderer triggered a second Create")
            reused = ctx.load_mapped_scene(descriptor)
            if reused != generation_after_viz or ctx.native_load_count != load_after_viz:
                result["generation_overwritten"] = True
                raise RuntimeError("renderer load overwrote scene_generation")
            ctx.create_offscreen_view(VIEW_ID, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
            compiled = _wait_for_rtt_compiled(ctx.native_module(), log_path)
            training_before = _snapshot_training_camera(ctx.native_module(), VIEW_ID)
            pose_before_step = int(probe.counts["set_offscreen_camera_pose"])
            proj_before_step = int(probe.counts["set_offscreen_camera_projection"])
            offscreen_before_step = int(probe.counts["create_offscreen_view"])
            if ctx.topology is not ContextTopology.COEXISTENCE:
                raise RuntimeError(f"expected coexistence, got {ctx.topology.value}")
            if ctx.tick_owner is not ContextHolderKind.RENDERER:
                raise RuntimeError(f"expected tick_owner=renderer, got {ctx.tick_owner}")
            viz.step(0.01)
            if probe.counts["create"] != create_after_viz:
                result["second_create_calls"] = probe.counts["create"] - create_after_viz
                raise RuntimeError("visualizer step triggered a second Create")
            if int(ctx.scene_generation or 0) != generation_after_viz:
                result["generation_overwritten"] = True
                raise RuntimeError("scene_generation changed after visualizer step in coexistence")
            if probe.counts["create_offscreen_view"] != offscreen_before_step or probe.counts["destroy_offscreen_view"]:
                result["training_camera_rewritten_by_visualizer"] = True
                raise RuntimeError("visualizer mutated offscreen views after the renderer created one")
            if probe.counts["set_offscreen_camera_pose"] != pose_before_step or probe.counts["set_offscreen_camera_projection"] != proj_before_step:
                result["training_camera_rewritten_by_visualizer"] = True
                raise RuntimeError("visualizer rewrote the training camera after renderer setup")
            if probe.counts["request_frame_capture"]:
                result["used_request_frame_capture"] = True
                raise RuntimeError("request_frame_capture was used")
            if viz.current_image_view is not None:
                raise RuntimeError("visualizer filled Camera.data / image view")
            training_after = _snapshot_training_camera(ctx.native_module(), VIEW_ID)
            result["training_camera_before"] = training_before
            result["training_camera_after"] = training_after
            result["rtt_color_size"] = {
                "width": compiled["color"]["width"],
                "height": compiled["color"]["height"],
            }
            result["generation"] = generation_after_viz
            result["native_load_count"] = ctx.native_load_count
            result["native_create_count"] = ctx.native_create_count
        else:
            raise RuntimeError(f"unknown first holder {first}")

        if socket_guard.listens:
            raise RuntimeError(f"Python-level TCP listen: binds={socket_guard.binds}")
        result["python_socket_binds"] = [str(b) for b in socket_guard.binds]
        result["host"] = _assert_single_host(ctx)
        result["topology"] = ctx.topology.value
        result["tick_owner"] = None if ctx.tick_owner is None else ctx.tick_owner.value
        result["refcount"] = int(ctx.refcount)
        result["same_instance"] = True
        result["probe"] = dict(probe.counts)
        result["ok"] = (
            result["second_create_calls"] == 0
            and not result["generation_overwritten"]
            and not result["training_camera_rewritten_by_visualizer"]
            and not result["used_request_frame_capture"]
            and ctx.native_create_count == 1
        )
        _log(log_path, f"shared session first={first} " + json.dumps({k: result[k] for k in ("ok", "native_create_count", "generation", "topology", "tick_owner")}, default=str))
        return result
    finally:
        socket_guard.restore()
        if viz is not None:
            try:
                viz.close()
            except Exception as exc:  # noqa: BLE001
                _log(log_path, f"shared visualizer close: {exc}")
        if renderer_lease is not None:
            try:
                renderer_lease.close()
            except Exception as exc:  # noqa: BLE001
                _log(log_path, f"shared renderer close: {exc}")


def test_kitless_unit_regression(evidence: Path, log_path: Path) -> dict[str, Any]:
    """Gate 4: existing non-Host kitless unit tests in source/isaaclab_o3de/test/."""
    test_dir = Path(__file__).resolve().parent
    files = [str(test_dir / name) for name in KITLESS_TESTS if (test_dir / name).is_file()]
    missing = [name for name in KITLESS_TESTS if not (test_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"kitless test files missing: {missing}")
    cmd = [_python(), "-m", "pytest", "-q", "-m", "kitless and unit", "--tb=short", *files]
    _log(log_path, f"kitless unit pytest cmd={cmd}")
    env = os.environ.copy()
    env["TEMP"] = r"C:\Users\cloud.jin\Workspace\tmp"
    env["TMP"] = r"C:\Users\cloud.jin\Workspace\tmp"
    env["PYTHONUNBUFFERED"] = "1"
    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=CASE_TIMEOUT_SEC,
        cwd=str(test_dir),
    )
    stdout_path = evidence / "kitless_unit_stdout.log"
    stderr_path = evidence / "kitless_unit_stderr.log"
    stdout_path.write_text(completed.stdout or "", encoding="utf-8")
    stderr_path.write_text(completed.stderr or "", encoding="utf-8")
    payload = {
        "ok": completed.returncode == 0,
        "exit": completed.returncode,
        "cmd": cmd,
        "files": files,
        "stdout_tail": (completed.stdout or "")[-4000:],
        "stderr_tail": (completed.stderr or "")[-2000:],
        "n02_resource_release_gap_open": True,
    }
    _write_json(evidence / "kitless_unit_result.json", payload)
    _log(log_path, f"kitless unit exit={completed.returncode} ok={payload['ok']}")
    if completed.returncode != 0:
        raise RuntimeError(f"kitless unit tests failed, exit={completed.returncode}; see kitless_unit_stdout.log")
    return payload


def _run_case_subprocess(case: str, evidence: Path, log_path: Path) -> dict[str, Any]:
    env = os.environ.copy()
    env["TEMP"] = r"C:\Users\cloud.jin\Workspace\tmp"
    env["TMP"] = r"C:\Users\cloud.jin\Workspace\tmp"
    env["ISAACLAB_R08_EVIDENCE"] = str(evidence)
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [_python(), str(Path(__file__).resolve()), "--case", case]
    _log(log_path, f"subprocess start case={case} cmd={cmd}")
    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=CASE_TIMEOUT_SEC,
    )
    (evidence / f"{case}_stdout.log").write_text(completed.stdout or "", encoding="utf-8")
    (evidence / f"{case}_stderr.log").write_text(completed.stderr or "", encoding="utf-8")
    payload_path = evidence / f"{case}_result.json"
    payload: dict[str, Any] = {
        "ok": False,
        "exit": completed.returncode,
        "stdout_tail": (completed.stdout or "")[-2000:],
    }
    if payload_path.is_file():
        try:
            payload.update(json.loads(payload_path.read_text(encoding="utf-8")))
        except json.JSONDecodeError as exc:
            payload["json_error"] = str(exc)
    payload["exit"] = completed.returncode
    payload["ok"] = bool(payload.get("ok")) and completed.returncode == 0
    _log(log_path, f"subprocess end case={case} exit={completed.returncode} ok={payload.get('ok')}")
    if completed.returncode != 0 and completed.returncode != -1073741819:
        _log(log_path, f"subprocess stderr tail: {(completed.stderr or '')[-1500:]}")
    if completed.returncode == -1073741819:
        payload["crashed"] = True
        payload["crash"] = "0xC0000005"
        payload["ok"] = False
        _log(log_path, f"subprocess case={case} crashed with ACCESS_VIOLATION")
    return payload


def run_r08(evidence: Path = EVIDENCE) -> dict[str, Any]:
    evidence.mkdir(parents=True, exist_ok=True)
    log_path = evidence / "r08.log"
    if log_path.exists():
        log_path.unlink()
    _log(log_path, "R08 NativeO3DEVisualizer / O3DENativeContext probe start")
    _log(log_path, f"python={_python()} version={sys.version.replace(chr(10), ' ')}")
    _log(log_path, "N02 historical resource-release assertion gap remains OPEN")
    _log(log_path, "same-process Close() then Create() remains forbidden")
    result: dict[str, Any] = {
        "ok": False,
        "pid": os.getpid(),
        "used_env_step": False,
        "used_sim_step": False,
        "used_request_frame_capture": False,
        "n02_resource_release_gap_open": True,
        "phase1_complete": False,
        "phase0_unconditional": False,
        "pyd": str(PROJECT / "build" / "windows" / "bin" / "host_profile" / "isaaclab_o3de_native.pyd"),
    }
    # Non-host regression first: no Atom Host. Then serial Host sessions, never in parallel.
    result["kitless_unit"] = test_kitless_unit_regression(evidence, log_path)
    result["viewport_only"] = _run_case_subprocess("viewport_only", evidence, log_path)
    if not result["viewport_only"].get("ok"):
        result["ok"] = False
        _write_json(evidence / "r08_result.json", result)
        raise RuntimeError("R08 viewport_only case failed; stopping the batch")
    result["arrival_visualizer_then_renderer"] = _run_case_subprocess(
        "arrival_viz_then_renderer", evidence, log_path
    )
    if not result["arrival_visualizer_then_renderer"].get("ok"):
        result["ok"] = False
        _write_json(evidence / "r08_result.json", result)
        raise RuntimeError("R08 arrival_viz_then_renderer case failed; stopping the batch")
    result["arrival_renderer_then_visualizer"] = _run_case_subprocess(
        "arrival_renderer_then_viz", evidence, log_path
    )
    if not result["arrival_renderer_then_visualizer"].get("ok"):
        result["ok"] = False
        _write_json(evidence / "r08_result.json", result)
        raise RuntimeError("R08 arrival_renderer_then_viz case failed; stopping the batch")

    result["gates"] = {
        "viewport_only_no_training_camera_or_capture": bool(result["viewport_only"].get("ok"))
        and not bool(result["viewport_only"].get("created_training_offscreen_camera"))
        and not bool(result["viewport_only"].get("wrote_camera_data"))
        and not bool(result["viewport_only"].get("used_request_frame_capture"))
        and not bool(result["viewport_only"].get("tcp_listen")),
        "repeated_close_idempotent_process_alive": bool(
            result["viewport_only"].get("process_survived_repeated_close")
        )
        and bool(result["viewport_only"].get("ok")),
        "shared_context_no_second_create_or_generation_overwrite": bool(
            result["arrival_visualizer_then_renderer"].get("ok")
        )
        and bool(result["arrival_renderer_then_visualizer"].get("ok"))
        and int(result["arrival_visualizer_then_renderer"].get("second_create_calls") or 0) == 0
        and int(result["arrival_renderer_then_visualizer"].get("second_create_calls") or 0) == 0
        and not bool(result["arrival_visualizer_then_renderer"].get("generation_overwritten"))
        and not bool(result["arrival_renderer_then_visualizer"].get("generation_overwritten")),
        "viewport_does_not_rewrite_training_camera": not bool(
            result["arrival_visualizer_then_renderer"].get("training_camera_rewritten_by_visualizer")
        )
        and not bool(
            result["arrival_renderer_then_visualizer"].get("training_camera_rewritten_by_visualizer")
        )
        and bool(result["arrival_visualizer_then_renderer"].get("ok"))
        and bool(result["arrival_renderer_then_visualizer"].get("ok")),
        "kitless_unit_no_regression": bool(result["kitless_unit"].get("ok")),
    }
    result["ok"] = all(result["gates"].values())
    result["all_gates"] = result["ok"]
    _write_json(evidence / "r08_result.json", result)
    _log(log_path, "R08 summary " + json.dumps({"ok": result["ok"], "gates": result["gates"]}, default=str))
    if not result["ok"]:
        raise RuntimeError("R08 self-test did not pass")
    return result


def test_r08_native_visualizer_context() -> None:
    run_r08()


def _case_evidence() -> Path:
    return Path(os.environ.get("ISAACLAB_R08_EVIDENCE", str(EVIDENCE)))


if __name__ == "__main__":
    case = "all"
    if len(sys.argv) >= 3 and sys.argv[1] == "--case":
        case = sys.argv[2]
    evidence = _case_evidence()
    evidence.mkdir(parents=True, exist_ok=True)
    if case == "all":
        payload = run_r08(evidence)
        if not payload.get("ok"):
            raise SystemExit("R08 self-test did not pass")
    elif case == "kitless_unit":
        log_path = evidence / "kitless_unit.log"
        payload = test_kitless_unit_regression(evidence, log_path)
        _write_json(evidence / "kitless_unit_result.json", payload)
        if not payload.get("ok"):
            raise SystemExit("kitless_unit case failed")
    elif case == "viewport_only":
        log_path = evidence / "viewport_only.log"
        payload = test_viewport_only(log_path)
        _write_json(evidence / "viewport_only_result.json", payload)
        if not payload.get("ok"):
            raise SystemExit("viewport_only case failed")
    elif case == "arrival_viz_then_renderer":
        log_path = evidence / "arrival_viz_then_renderer.log"
        payload = _run_shared_session("visualizer", log_path)
        _write_json(evidence / "arrival_viz_then_renderer_result.json", payload)
        if not payload.get("ok"):
            raise SystemExit("arrival_viz_then_renderer case failed")
    elif case == "arrival_renderer_then_viz":
        log_path = evidence / "arrival_renderer_then_viz.log"
        payload = _run_shared_session("renderer", log_path)
        _write_json(evidence / "arrival_renderer_then_viz_result.json", payload)
        if not payload.get("ok"):
            raise SystemExit("arrival_renderer_then_viz case failed")
    else:
        raise SystemExit(f"unknown case {case}")
