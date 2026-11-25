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

from isaaclab_o3de.native import DEFAULT_ENGINE, DEFAULT_PROJECT, PROFILE_BIN, load_native
from isaaclab_o3de.native.provider import NativeSceneBinding

if TYPE_CHECKING:
    from isaaclab.sim import SimulationContext
    from isaaclab.visualizers.visualizer_cfg import VisualizerCfg


class NativeO3DEVisualizer(BaseVisualizer):
    """One owned native context; no external GameLauncher, TCP, pose shm, or fallback.

    This N03 backend supports explicit rigid visual mappings and synchronous CPU poses only.
    It never initializes a solver or advances simulation, and camera observations are not supported.
    """

    def __init__(self, cfg: VisualizerCfg):
        super().__init__(cfg)
        if self.cfg.backend.mode != "native":
            raise ValueError("NativeO3DEVisualizer requires mode=native")
        self._native = None
        self._binding: NativeSceneBinding | None = None
        self._owns_host = False
        self._close_requested = False
        self._frame_id = 0
        self._visible_paths: list[str] = []
        self.generation: int | None = None
        self.last_submit: dict | None = None
        self.last_tick: dict | None = None
        self.mapping_proof: list[dict] = []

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
            backend = self.cfg.backend
            objects = backend.native_objects
            if backend.native_auto_mapping:
                from isaaclab_o3de.native.asset_catalog import build_auto_objects
                project=Path(backend.o3de_project_path or DEFAULT_PROJECT)
                provider=sim.get_scene_data_provider()
                objects,self.mapping_proof=build_auto_objects(provider,sim.stage,provider.num_envs,project,sim.get_clone_plan())
            elif backend.native_mapping_path:
                from .clone_source_visuals import build_objects

                project = Path(backend.o3de_project_path or DEFAULT_PROJECT)
                mapping = json.loads(Path(backend.native_mapping_path).read_text(encoding="utf-8-sig"))
                provider = sim.get_scene_data_provider()
                objects, self.mapping_proof = build_objects(
                    provider, sim.stage, mapping, provider.num_envs, project, plan=sim.get_clone_plan()
                )
            self._binding = NativeSceneBinding(sim.get_scene_data_provider(), objects)
            visible = None if self._env_ids is None else set(self._env_ids)
            self._visible_paths = []
            for path in self._binding.paths:
                env = re.search(r"/env_(\d+)(?:/|$)", path)
                if visible is None or env is None or int(env[1]) in visible:
                    self._visible_paths.append(path)
            self._native = load_native()  # Missing/mismatched DLLs are hard errors, never transport fallback.
            if self._native.is_open():
                raise RuntimeError("a native context is already open and is not owned by this visualizer")
            self._native.create(
                engine_path=str(DEFAULT_ENGINE),
                project_path=str(self.cfg.backend.o3de_project_path or DEFAULT_PROJECT),
                profile_bin_path=str(PROFILE_BIN),
                log_path=self.cfg.backend.native_log_path,
            )
            self._owns_host = True
            if backend.native_disable_remote_console:
                console = json.loads(self._native.remote_console(True))
                if console.get("after_enabled") is not False or console.get("after_started") is not False:
                    raise RuntimeError("owned native RemoteConsole did not disable")
            self.generation = self._native.load_mapped_scene(self._binding.scene_descriptor)
            for _ in range(300):
                info = json.loads(self._native.get_mapped_scene())
                if info["generation"] != self.generation:
                    raise RuntimeError("mapped scene generation changed during initialization")
                if all(v["model_ready"] for o in info["objects"] for v in o["visuals"]):
                    self._is_initialized = True
                    return
                self._native.tick()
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
        return json.loads(self._native.get_mapped_scene())

    def step(self, dt: float, *, paths: list[str] | None = None) -> None:
        """Publish a frame and tick Atom; optional subset leaves other mapped entities unchanged."""
        if not self.is_running():
            raise RuntimeError("native visualizer is not initialized or is closed")
        selected = self._visible_paths if paths is None else paths
        if any(path not in self._visible_paths for path in selected):
            raise ValueError("unknown or non-visible requested provider path")
        frame = self._binding.snapshot(paths=selected)
        frame_id = self._frame_id
        self.last_submit = self._native.update_transforms(
            frame_id, frame.ids, frame.positions, frame.quaternions
        )
        self._frame_id += 1
        self._native.tick()
        self.last_tick = self._native.last_tick_receipt()
        self._close_requested = self.last_tick["close_requested"]
        if self.last_tick["last_applied_frame_id"] != frame_id or self.last_tick["applied_count"] != len(frame.ids):
            raise RuntimeError("native tick did not apply the accepted provider frame")
        self._sim_time += dt

    def is_running(self) -> bool:
        return bool(
            self._is_initialized and not self._is_closed and not self._close_requested
            and self._owns_host and self._native is not None and self._native.is_open()
        )

    def close(self) -> None:
        try:
            if self._owns_host:
                self._owns_host = False
                self._native.close()
        finally:
            self._binding = None
            self._visible_paths = []
            self._is_initialized = False
            super().close()
