# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Synchronous in-process O3DE visualization of the authoritative SceneDataProvider."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import TYPE_CHECKING

from isaaclab.visualizers.base_visualizer import BaseVisualizer
from isaaclab.visualizers.visualizer_cfg import PerspectiveCameraCfg

from isaaclab_o3de.native import DEFAULT_ENGINE, DEFAULT_PROJECT, PROFILE_BIN
from isaaclab_o3de.native.provider import NativeSceneBinding
from isaaclab_o3de.native_context import ContextHolderKind, NativeContextLease, O3DENativeContext

if TYPE_CHECKING:
    from isaaclab.sim import SimulationContext
    from isaaclab.visualizers.visualizer_cfg import VisualizerCfg


class NativeO3DEVisualizer(BaseVisualizer):
    """Viewport-only holder of the shared ``O3DENativeContext`` / Native Host.

    This N03 backend supports explicit rigid visual mappings and synchronous CPU poses only.
    It never initializes a solver or advances simulation, and camera observations are not supported.
    It does not create a second Host, a training offscreen camera, TCP, or pose shm, and it never
    fills ``Camera.data`` or uses ``request_frame_capture`` as a renderer stand-in.
    """

    def __init__(self, cfg: VisualizerCfg):
        super().__init__(cfg)
        if self.cfg.backend.mode != "native":
            raise ValueError("NativeO3DEVisualizer requires mode=native")
        self._context: O3DENativeContext | None = None
        self._lease: NativeContextLease | None = None
        self._binding: NativeSceneBinding | None = None
        self._close_requested = False
        self._frame_id = 0
        self._visible_paths: list[str] = []
        self.generation: int | None = None
        self.last_submit: dict | None = None
        self.last_tick: dict | None = None
        self.mapping_proof: list[dict] = []
        self.reused_mapped_scene_binding = False
        self._sim = None
        self._task_lighting = None

    def initialize(self, sim: SimulationContext, *, cameras: list) -> None:
        if self._is_initialized or self._is_closed:
            raise RuntimeError("native visualizer cannot be initialized twice or after close")
        if (
            self.cfg.view is not None or self.cfg.streaming_view
            or any(not isinstance(camera, PerspectiveCameraCfg) for camera in cameras)
        ):
            raise ValueError("N03 native camera observations/views are not supported")
        if sum(bool(x) for x in (self.cfg.backend.native_auto_mapping,self.cfg.backend.native_mapping_path,self.cfg.backend.native_objects))>1:
            raise ValueError("select exactly one mapping source: native_auto_mapping, native_mapping_path, native_objects")
        try:
            super().initialize(sim, cameras=cameras)
            self._sim = sim
            backend = self.cfg.backend
            # If a renderer (or earlier holder) already loaded the mapped scene,
            # reuse its binding. Do not call build_auto_objects() again: the
            # Host may have locked Cache/pc product files (R12 PermissionError).
            existing = O3DENativeContext.instance()
            reusable = (
                existing is not None
                and not existing.is_failed()
                and existing.is_open()
                and existing.mapped_scene_binding is not None
            )
            self.reused_mapped_scene_binding = bool(reusable)
            if not reusable:
                objects = backend.native_objects
                if backend.native_auto_mapping:
                    from isaaclab_o3de.native.asset_catalog import build_auto_objects
                    project=Path(backend.o3de_project_path or DEFAULT_PROJECT)
                    provider=sim.get_scene_data_provider()
                    objects,self.mapping_proof,_path_map,_textured=build_auto_objects(provider,sim.stage,provider.num_envs,project,sim.get_clone_plan())
                elif backend.native_mapping_path:
                    from .clone_source_visuals import build_objects

                    project = Path(backend.o3de_project_path or DEFAULT_PROJECT)
                    mapping = json.loads(Path(backend.native_mapping_path).read_text(encoding="utf-8-sig"))
                    provider = sim.get_scene_data_provider()
                    objects, self.mapping_proof = build_objects(
                        provider, sim.stage, mapping, provider.num_envs, project, plan=sim.get_clone_plan()
                    )
                self._binding = NativeSceneBinding(sim.get_scene_data_provider(), objects)
            # Shared Context: attach if a Host already exists; never a second Create.
            self._lease = O3DENativeContext.acquire_lease(
                engine_path=str(DEFAULT_ENGINE),
                project_path=str(backend.o3de_project_path or DEFAULT_PROJECT),
                profile_bin_path=str(PROFILE_BIN),
                log_path=backend.native_log_path,
                holder=ContextHolderKind.VISUALIZER,
                allow_create_host=True,
            )
            self._context = self._lease.context
            if reusable:
                shared = self._context.mapped_scene_binding
                if shared is None:
                    raise RuntimeError("shared Context lost its mapped scene binding during attach")
                self._binding = shared
                self.mapping_proof = list(self._context.mapped_scene_proof or [])
            visible = None if self._env_ids is None else set(self._env_ids)
            self._visible_paths = []
            for path in self._binding.paths:
                env = re.search(r"/env_(\d+)(?:/|$)", path)
                if visible is None or env is None or int(env[1]) in visible:
                    self._visible_paths.append(path)
            native = self._context.native_module()
            if backend.native_disable_remote_console:
                console = json.loads(native.remote_console(True))
                if console.get("after_enabled") is not False or console.get("after_started") is not False:
                    raise RuntimeError("owned native RemoteConsole did not disable")
            self.generation = self._context.load_mapped_scene(self._binding.scene_descriptor)
            if self._context.mapped_scene_binding is None:
                self._context.register_mapped_scene_binding(self._binding, self.mapping_proof)
            info = None
            for _ in range(300):
                info = json.loads(native.get_mapped_scene())
                if info["generation"] != self.generation:
                    raise RuntimeError("mapped scene generation changed during initialization")
                if all(v["model_ready"] for o in info["objects"] for v in o["visuals"]):
                    if hasattr(native, "apply_task_lighting"):
                        from isaaclab_o3de.native.task_lighting import apply_stage_lighting

                        self._task_lighting = apply_stage_lighting(
                            sim.stage,
                            native,
                            ticks=30,
                            tick_fn=self._context.tick_if_idle,
                        )
                    self._is_initialized = True
                    # Link-local limb/finger meshes spawn at identity. Publish the
                    # current provider frame now so the first viewport/offscreen
                    # image is assembled even if the caller never reaches step().
                    # The renderer remains the unique pose submitter when it owns tick.
                    if self._context.tick_owner is not ContextHolderKind.RENDERER:
                        self._submit_visible_poses()
                    return
                # Viewport holder always pumps through tick_if_idle (renderer is unique tick_owner).
                self._context.tick_if_idle()
            raise TimeoutError(f"native mapped model assets did not become ready within 300 ticks; last state: {info}")
        except Exception as exc:
            try:
                self.close()
            except Exception as cleanup:
                exc.add_note(f"native cleanup also failed: {cleanup}")
            raise

    @property
    def scene_info(self) -> dict:
        """Actual mapped owner/visual entity IDs and model readiness for the bound generation."""
        if not self.is_running():
            raise RuntimeError("native scene is not running")
        assert self._context is not None
        self._context.raise_if_failed()
        return json.loads(self._context.native_module().get_mapped_scene())

    def step(self, dt: float, *, paths: list[str] | None = None) -> None:
        """Publish a frame and tick Atom; optional subset leaves other mapped entities unchanged."""
        if not self.is_running():
            raise RuntimeError("native visualizer is not initialized or is closed")
        assert self._context is not None and self._binding is not None
        self._context.raise_if_failed()
        selected = self._visible_paths if paths is None else paths
        if any(path not in self._visible_paths for path in selected):
            raise ValueError("unknown or non-visible requested provider path")
        # Coexistence (§3.5): the renderer is the unique tick_owner and owns the
        # single pose submit + offscreen capture for this physics step. The
        # viewport may only pump tick_if_idle() (a no-op while readback is
        # pending; a display tick is allowed only after that readback). It must
        # not submit a second pose batch or require last_applied_frame_id to
        # match a visualizer-local frame_id.
        renderer_owns_tick = self._context.tick_owner is ContextHolderKind.RENDERER
        self._refresh_task_lighting_if_changed()
        if not renderer_owns_tick:
            self._submit_visible_poses(paths=selected)
        else:
            ticked = self._context.tick_if_idle()
            native = self._context.native_module()
            self.last_tick = native.last_tick_receipt() if hasattr(native, "last_tick_receipt") else {"ticked": ticked}
            if self.last_tick and "close_requested" in self.last_tick:
                self._close_requested = bool(self.last_tick["close_requested"])
        self._sim_time += dt

    def _submit_visible_poses(self, paths: list[str] | None = None) -> None:
        """Submit the current provider poses for visible mapped owners and tick."""
        assert self._context is not None and self._binding is not None
        selected = self._visible_paths if paths is None else paths
        frame = self._binding.snapshot(paths=selected)
        frame_id = self._frame_id
        # NativeSceneBinding.snapshot already returns C-contiguous id / pose buffers.
        self.last_submit = self._context.update_transforms(
            frame_id, frame.ids, frame.positions, frame.quaternions
        )
        self._frame_id += 1
        ticked = self._context.tick_if_idle()
        self.last_tick = self._context.native_module().last_tick_receipt()
        self._close_requested = bool(self.last_tick["close_requested"])
        if ticked:
            if self.last_tick["last_applied_frame_id"] != frame_id or self.last_tick["applied_count"] != len(frame.ids):
                raise RuntimeError("native tick did not apply the accepted provider frame")

    def _refresh_task_lighting_if_changed(self) -> None:
        """Re-read USD lights on visualizer steps; apply only when they changed."""
        if self._sim is None or self._context is None:
            return
        native = self._context.native_module()
        if native is None or not hasattr(native, "apply_task_lighting"):
            return
        from isaaclab_o3de.native.task_lighting import apply_stage_lighting_if_changed

        self._task_lighting = apply_stage_lighting_if_changed(
            self._sim.stage,
            native,
            previous=self._task_lighting,
            ticks=30,
            tick_fn=self._context.tick_if_idle,
        )

    def is_running(self) -> bool:
        return bool(
            self._is_initialized and not self._is_closed and not self._close_requested
            and self._lease is not None and not self._lease.released
            and self._context is not None and self._context.is_open()
            and not self._context.is_failed()
        )

    def close(self) -> None:
        """Idempotent holder close: drop this lease only. The last holder shuts the Host."""
        try:
            lease = self._lease
            self._lease = None
            self._context = None
            if lease is not None:
                # NativeContextLease.close() is idempotent and does not force-close a shared Host.
                lease.close()
        finally:
            self._binding = None
            self._visible_paths = []
            self._is_initialized = False
            super().close()
