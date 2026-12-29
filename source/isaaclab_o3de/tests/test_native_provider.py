# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Offline provider-boundary contracts, not real Newton/Host acceptance evidence."""

from __future__ import annotations

import json
import unittest

import numpy as np
import pytest
import warp as wp

from isaaclab.scene_data import SceneDataBackend, SceneDataFormat, SceneDataProvider

pytestmark = pytest.mark.kitless

P0 = "/World/envs/env_0/Cube"
P1 = "/World/envs/env_1/Cube"
PRODUCT = "objects/_primitives/_box_1x1.fbx.azmodel"


def binding_type():
    try:
        from isaaclab_o3de.native.provider import NativeSceneBinding
    except ModuleNotFoundError as exc:
        if exc.name == "isaaclab_o3de.native.provider":
            raise AssertionError("N03 native provider binding is not implemented") from exc
        raise
    return NativeSceneBinding


def scene_object(path):
    return {"path": path, "visuals": [{"product": PRODUCT, "scale": [0.3, 0.2, 0.1]}]}


class PublishedCpuBackend(SceneDataBackend):
    """Explicit offline publication fixture; not a real simulation backend."""

    def __init__(self, paths=(P1, P0)):
        self.paths = list(paths)
        by_path = {
            P0: [0.25, -1.5, 2.0, 0.0, 0.0, 0.6, 0.8],
            P1: [6.25, -1.5, 2.0, 0.6, 0.0, 0.0, 0.8],
        }
        self.publication = SceneDataFormat.Transform()
        self.publication.transforms = wp.array([by_path[p] for p in paths], dtype=wp.transformf, device="cpu")
        self.transforms_timestamp = 7

    @property
    def transforms(self):
        return self.publication

    @property
    def transform_count(self):
        return len(self.paths)

    @property
    def transform_paths(self):
        return list(self.paths)


class NativeProviderTests(unittest.TestCase):
    def setUp(self):
        self.backend = PublishedCpuBackend()
        self.provider = SceneDataProvider(self.backend)

    def test_world_offsets_xyzw_and_owned_native_cpu_arrays(self):
        before = self.backend.publication.transforms.numpy().copy()
        binding = binding_type()(self.provider, [scene_object(P1), scene_object(P0)])
        frame = binding.snapshot()
        self.assertEqual(frame.paths, (P0, P1))
        np.testing.assert_array_equal(frame.ids, [1, 2])
        np.testing.assert_array_equal(frame.positions, [[0.25, -1.5, 2], [6.25, -1.5, 2]])
        np.testing.assert_array_equal(frame.quaternions, np.array([[0, 0, 0.6, 0.8], [0.6, 0, 0, 0.8]], np.float32))
        self.assertEqual(frame.provider_timestamp, 7)
        for a, dtype, shape in (
            (frame.ids, "int64", (2,)),
            (frame.positions, "float32", (2, 3)),
            (frame.quaternions, "float32", (2, 4)),
        ):
            self.assertEqual(a.dtype, np.dtype(dtype))
            self.assertTrue(a.dtype.isnative and a.flags.c_contiguous)
            self.assertEqual(a.shape, shape)
            self.assertFalse(np.shares_memory(a, self.backend.publication.transforms.numpy()))
        frame.positions.fill(99)
        frame.quaternions.fill(0)
        np.testing.assert_array_equal(self.backend.publication.transforms.numpy(), before)

    def test_ids_are_stable_across_initial_publication_and_descriptor_order(self):
        first = binding_type()(self.provider, [scene_object(P1), scene_object(P0)])
        second = binding_type()(SceneDataProvider(PublishedCpuBackend((P0, P1))), [scene_object(P0), scene_object(P1)])
        self.assertEqual(first.scene_descriptor, second.scene_descriptor)
        self.assertEqual(json.loads(first.scene_descriptor)["objects"][1]["id"], 2)

    def test_subset_selection_empty_batch_and_unknown_path(self):
        binding = binding_type()(self.provider, [scene_object(P0), scene_object(P1)])
        frame = binding.snapshot(paths=[P1])
        np.testing.assert_array_equal(frame.ids, [2])
        np.testing.assert_array_equal(frame.positions, [[6.25, -1.5, 2]])
        empty = binding.snapshot(paths=[])
        self.assertEqual(empty.positions.shape, (0, 3))
        self.assertEqual(empty.quaternions.shape, (0, 4))
        with self.assertRaisesRegex(ValueError, "unknown"):
            binding.snapshot(paths=["/absent"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            binding.snapshot(paths=[P0, P0])

    def test_layout_change_is_rejected_before_sampling_a_stale_map(self):
        binding = binding_type()(self.provider, [scene_object(P0), scene_object(P1)])
        self.backend.paths.reverse()
        with self.assertRaisesRegex(RuntimeError, "layout"):
            binding.snapshot()

    def test_explicit_visual_mapping_cannot_escape_or_fake_missing_objects(self):
        cls = binding_type()
        with self.assertRaisesRegex(ValueError, "published"):
            cls(self.provider, [scene_object("/not/published")])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            cls(self.provider, [scene_object(P0), scene_object(P0)])
        for product in ("../outside.azmodel", "C:/outside.azmodel", "\\server/file.azmodel"):
            entry = scene_object(P0)
            entry["visuals"][0]["product"] = product
            with self.subTest(product=product), self.assertRaisesRegex(ValueError, "product"):
                cls(self.provider, [entry])
        entry = scene_object(P0)
        entry["visuals"] = []
        with self.assertRaisesRegex(ValueError, "visual"):
            cls(self.provider, [entry])

    def test_bad_publication_is_not_normalized_into_a_valid_pose(self):
        binding = binding_type()(self.provider, [scene_object(P0), scene_object(P1)])
        bad = self.backend.publication.transforms.numpy().copy()
        bad[0, 3:] = 0
        self.backend.publication.transforms.assign(bad)
        with self.assertRaisesRegex(ValueError, "quaternion"):
            binding.snapshot()


if __name__ == "__main__":
    unittest.main(verbosity=2)
