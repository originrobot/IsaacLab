# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Offline lifecycle contracts with explicit fake Host; real-host acceptance is separate."""

import gc
import importlib
import json
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import numpy as np
import pytest

from isaaclab.scene_data import SceneDataProvider
from isaaclab.visualizers.visualizer_cfg import PerspectiveCameraCfg, VisualizerCfg
from isaaclab_o3de.visualizers.o3de_visualizer_cfg import O3DEBackendCfg
from test_native_provider import P0, P1, PublishedCpuBackend, scene_object

pytestmark = pytest.mark.kitless


class FakeHost:
    """Offline native boundary, not evidence of actual C++ or model loading."""

    def __init__(self, failure=None):
        self.calls = []
        self.open = False
        self.failure = failure
        self.frame = -1
        self.count = 0

    def is_open(self):
        return self.open

    def create(self, **kwargs):
        self.calls.append("create")
        if self.failure == "create":
            raise RuntimeError("explicit init failure")
        self.open = True

    def load_mapped_scene(self, descriptor):
        self.calls.append("mapped")
        if self.failure == "mapped":
            raise RuntimeError("explicit mapping failure")
        self.objects = json.loads(descriptor)["objects"]
        return 7

    def get_mapped_scene(self):
        return json.dumps({"generation": 7, "objects": [
            {"id": o["id"], "path": o["path"], "entity_id": o["id"] + 100,
             "visuals": [{"product": v["product"], "entity_id": o["id"] + 200, "model_ready": self.failure != "ready",
                          "asset_ready": True, "mesh_feature_processor": self.failure != "ready"}
                         for v in o["visuals"]]} for o in self.objects]})

    def update_transforms(self, frame_id, ids, positions, quaternions):
        self.calls.append("submit")
        self.frame = frame_id
        self.count = len(ids)
        self.last_ids = ids.copy()
        self.last_positions = positions.copy()
        return {"frame_id": frame_id, "accepted_count": len(ids), "copied_bytes": len(ids) * 36}

    def tick(self):
        self.calls.append("tick")

    def last_tick_receipt(self):
        return {"last_applied_frame_id": self.frame, "applied_count": self.count, "close_requested": False}

    def close(self):
        self.calls.append("close")
        self.open = False


class NativeVisualizerTests(unittest.TestCase):
    def implementation(self):
        try:
            return importlib.import_module("isaaclab_o3de.visualizers.native_visualizer")
        except ModuleNotFoundError as exc:
            if exc.name == "isaaclab_o3de.visualizers.native_visualizer":
                raise AssertionError("N03 native visualizer is not implemented") from exc
            raise

    def test_modes_are_explicit_and_never_automatic_fallback(self):
        cfg = O3DEBackendCfg(mode="native")
        self.assertEqual(getattr(cfg, "mode", None), "native")
        self.assertIn("native_visualizer:NativeO3DEVisualizer", cfg.class_type)
        legacy = O3DEBackendCfg(mode="legacy")
        self.assertIn("o3de_visualizer:O3DEVisualizer", legacy.class_type)
        with self.assertRaises(ValueError):
            O3DEBackendCfg(mode="automatic-fallback")

    def test_provider_mapping_and_owned_frame_reach_only_native_boundary(self):
        module = self.implementation()
        host = FakeHost()
        backend = PublishedCpuBackend()
        provider = SceneDataProvider(backend)
        owner = SimpleNamespace(get_scene_data_provider=lambda: provider)
        before = backend.publication.transforms.numpy().copy()
        with patch.object(SceneDataProvider, "num_envs", new_callable=PropertyMock, return_value=2), \
             patch.object(module, "load_native", return_value=host), \
             patch("socket.socket", side_effect=AssertionError("native must not create TCP")):
            cfg = VisualizerCfg(backend=O3DEBackendCfg(
                mode="native", native_objects=[scene_object(P1), scene_object(P0)]
            ))
            viz = module.NativeO3DEVisualizer(cfg)
            viz.initialize(owner, cameras=[])
            viz.step(0.01, paths=[P1])
            np.testing.assert_array_equal(host.last_ids, [2])
            np.testing.assert_array_equal(host.last_positions, [[6.25, -1.5, 2]])
            self.assertEqual(viz.scene_info["generation"], 7)
            self.assertTrue(viz.is_running())
            viz.close()
            viz.close()
        self.assertEqual(host.calls, ["create", "mapped", "submit", "tick", "close"])
        np.testing.assert_array_equal(backend.publication.transforms.numpy(), before)
        self.assertFalse(viz.is_running())
        with self.assertRaises(RuntimeError):
            viz.step(0.01)

    def test_normal_config_route_accepts_viewport_hint_without_camera_observation(self):
        module = self.implementation()
        host = FakeHost()
        provider = SceneDataProvider(PublishedCpuBackend())
        cfg = VisualizerCfg(backend=O3DEBackendCfg(mode="native", native_objects=[scene_object(P0)]))
        with patch.object(SceneDataProvider, "num_envs", new_callable=PropertyMock, return_value=2), \
             patch.object(module, "load_native", return_value=host):
            viz = cfg.backend.class_type(cfg)
            self.assertIsInstance(viz, module.NativeO3DEVisualizer)
            viz.initialize(SimpleNamespace(get_scene_data_provider=lambda: provider), cameras=[PerspectiveCameraCfg()])
            self.assertIsNone(viz.current_image_view)
            viz.close()
        self.assertEqual(host.calls, ["create", "mapped", "close"])

    def test_mapping_failure_closes_only_owned_host_and_does_not_fallback(self):
        module = self.implementation()
        host = FakeHost("mapped")
        provider = SceneDataProvider(PublishedCpuBackend())
        with patch.object(SceneDataProvider, "num_envs", new_callable=PropertyMock, return_value=2), \
             patch.object(module, "load_native", return_value=host):
            cfg = VisualizerCfg(backend=O3DEBackendCfg(mode="native", native_objects=[scene_object(P0)]))
            viz = module.NativeO3DEVisualizer(cfg)
            with self.assertRaisesRegex(RuntimeError, "explicit mapping failure"):
                viz.initialize(SimpleNamespace(get_scene_data_provider=lambda: provider), cameras=[])
        self.assertEqual(host.calls, ["create", "mapped", "close"])
        self.assertFalse(viz.is_running())

    def test_unready_model_is_a_hard_error_with_last_native_state_and_owned_cleanup(self):
        module = self.implementation()
        host = FakeHost("ready")
        provider = SceneDataProvider(PublishedCpuBackend())
        cfg = VisualizerCfg(backend=O3DEBackendCfg(mode="native", native_objects=[scene_object(P0)]))
        with patch.object(SceneDataProvider, "num_envs", new_callable=PropertyMock, return_value=2), \
             patch.object(module, "load_native", return_value=host):
            viz = module.NativeO3DEVisualizer(cfg)
            with self.assertRaisesRegex(TimeoutError, "mesh_feature_processor"):
                viz.initialize(SimpleNamespace(get_scene_data_provider=lambda: provider), cameras=[])
        self.assertEqual(host.calls.count("tick"), 300)
        self.assertEqual(host.calls.count("close"), 1)
        self.assertFalse(viz.is_running())

    def test_failed_initialization_releases_borrowed_scene_owner_and_provider(self):
        module = self.implementation()

        class SourceOwner:
            def __init__(self):
                self.provider = SceneDataProvider(PublishedCpuBackend())

            def get_scene_data_provider(self):
                return self.provider

        for failure in ("dll", "mapping", "unowned"):
            with self.subTest(failure=failure):
                owner = SourceOwner()
                owner_ref = weakref.ref(owner)
                provider_ref = weakref.ref(owner.provider)
                host = FakeHost()
                host.open = failure == "unowned"
                cfg = VisualizerCfg(backend=O3DEBackendCfg(
                    mode="native", native_objects=[scene_object("/missing" if failure == "mapping" else P0)]
                ))
                load_failure = ImportError("missing DLL") if failure == "dll" else None
                with (
                    patch.object(SceneDataProvider, "num_envs", new_callable=PropertyMock, return_value=2),
                    patch.object(module, "load_native", side_effect=load_failure, return_value=host),
                ):
                    viz = module.NativeO3DEVisualizer(cfg)
                    with self.assertRaises((ImportError, ValueError, RuntimeError)):
                        viz.initialize(owner, cameras=[])
                del owner
                gc.collect()
                self.assertIsNone(owner_ref(), "failed initialization retained the scene owner")
                self.assertIsNone(provider_ref(), "failed initialization retained the provider publication")
                self.assertFalse(viz.is_running())
                self.assertEqual(host.calls, [])
                self.assertEqual(host.open, failure == "unowned")

    def test_missing_dll_and_existing_unowned_context_are_hard_errors(self):
        module = self.implementation()
        provider = SceneDataProvider(PublishedCpuBackend())
        owner = SimpleNamespace(get_scene_data_provider=lambda: provider)
        cfg = VisualizerCfg(backend=O3DEBackendCfg(mode="native", native_objects=[scene_object(P0)]))
        with patch.object(SceneDataProvider, "num_envs", new_callable=PropertyMock, return_value=2):
            with patch.object(module, "load_native", side_effect=ImportError("missing native DLL")):
                with self.assertRaisesRegex(ImportError, "missing native DLL"):
                    module.NativeO3DEVisualizer(cfg).initialize(owner, cameras=[])
            host = FakeHost()
            host.open = True
            with patch.object(module, "load_native", return_value=host):
                with self.assertRaisesRegex(RuntimeError, "already open"):
                    module.NativeO3DEVisualizer(cfg).initialize(owner, cameras=[])
            self.assertEqual(host.calls, [])
            self.assertTrue(host.open)


if __name__ == "__main__":
    unittest.main(verbosity=2)
