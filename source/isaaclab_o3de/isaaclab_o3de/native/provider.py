# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Read-only SceneDataProvider binding for the synchronous native CPU pose contract."""

from __future__ import annotations

import json
from time import perf_counter_ns
from dataclasses import dataclass
from typing import Any

import numpy as np

from isaaclab.scene_data import SceneDataFormat, SceneDataProvider


@dataclass(frozen=True)
class NativePoseFrame:
    """An owned, native-endian frame. Quaternions are xyzw; positions are already world-space."""

    paths: tuple[str, ...]
    ids: np.ndarray
    positions: np.ndarray
    quaternions: np.ndarray
    provider_timestamp: int


def _vector(value: Any, size: int, name: str) -> list[float]:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain {size} finite numbers")
    if name == "scale" and (array <= 0).any():
        raise ValueError("scale must be positive")
    if name == "quaternion" and abs(float(array @ array) - 1.0) > 1.0e-4:
        raise ValueError("quaternion must be unit length; normalization is not implicit")
    return array.tolist()


_STATIC_SCENE_ROOTS = ("/World/ground", "/World/Ground", "/World/GroundPlane")


def is_static_scene_path(path: str) -> bool:
    """True for unpublished GroundPlane / terrain owners that stay at spawn pose."""
    return any(path == root or path.startswith(root + "/") for root in _STATIC_SCENE_ROOTS)


def is_spawn_once_scene_path(path: str, published: set[str] | tuple[str, ...] | list[str]) -> bool:
    """True for unpublished visual owners that NativeHost keeps at the spawn pose.

    Ground/terrain remain the historical subset. Other authored visibles that
    Newton never publishes (for example a static work table) use the same
    spawn-once contract: they have no provider transform row.
    """
    return bool(path) and path not in set(published)


def _visual(value: dict) -> dict:
    if not isinstance(value, dict) or value.keys() - {"product", "position", "quaternion", "scale", "materials"}:
        raise ValueError("visual must contain only product, local transform fields, and optional materials")
    product = value.get("product", "")
    if (
        not isinstance(product, str)
        or not product.endswith(".azmodel")
        or any(c in product for c in "\\:\x00")
        or any(part in ("", ".", "..") for part in product.split("/"))
    ):
        raise ValueError("product must be a cache-relative .azmodel path without traversal")
    visual = {
        "product": product,
        "position": _vector(value.get("position", [0, 0, 0]), 3, "position"),
        "quaternion": _vector(value.get("quaternion", [0, 0, 0, 1]), 4, "quaternion"),
        "scale": _vector(value.get("scale", [1, 1, 1]), 3, "scale"),
    }
    if "materials" in value:
        from isaaclab_o3de.scene_import.native_material_payload import validate_native_materials

        visual["materials"] = validate_native_materials(value["materials"])
    return visual


class NativeSceneBinding:
    """Freeze explicit provider-path to int64-ID/model mappings for one scene generation.

    The provider remains authoritative. Sampling copies its publication, never advances physics,
    normalizes a quaternion, adds environment offsets, or writes the borrowed source arrays.
    A changed publication layout requires a new binding/scene generation, not an implicit remap.
    """

    def __init__(self, provider: SceneDataProvider, objects: list[dict]):
        self.last_observation: dict = {}
        # Opt-in borrowed CPU publication for post-step audit; never another device readback.
        # Observers must not mutate it. Its lifetime ends with the next snapshot attempt.
        self.capture_observation_source = False
        self.last_observation_source: np.ndarray | None = None
        self._provider = provider
        self._layout = tuple(provider.backend.transform_paths)
        if len(set(self._layout)) != len(self._layout) or len(self._layout) != provider.transform_count:
            raise ValueError("published transform layout must have unique paths and match its count")
        if not objects:
            raise ValueError("at least one mapped object with a visual is required")
        entries = {}
        for obj in objects:
            if not isinstance(obj, dict) or obj.keys() - {"path", "visuals"}:
                raise ValueError("object must contain only path and visuals")
            path = obj.get("path")
            if not isinstance(path, str) or (
                path not in self._layout and not is_spawn_once_scene_path(path, self._layout)
            ):
                raise ValueError(f"object path is not published: {path!r}")
            if path in entries:
                raise ValueError(f"duplicate object path: {path}")
            visuals = obj.get("visuals")
            if not isinstance(visuals, list) or not visuals:
                raise ValueError(f"object {path} requires at least one visual")
            entries[path] = [_visual(v) for v in visuals]
        self.paths = tuple(sorted(entries))
        self._ids = {path: index + 1 for index, path in enumerate(self.paths)}
        self._rows = {path: index for index, path in enumerate(self._layout)}
        self.scene_descriptor = json.dumps(
            {"objects": [{"id": self._ids[p], "path": p, "visuals": entries[p]} for p in self.paths]},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    def snapshot(self, paths: list[str] | None = None) -> NativePoseFrame:
        """Copy all or selected mapped poses; rejected batches cannot affect native state."""
        observation_start = perf_counter_ns()
        self.last_observation_source = None
        if tuple(self._provider.backend.transform_paths) != self._layout:
            raise RuntimeError("provider layout changed; create a new scene binding")
        selected = self.paths if paths is None else tuple(paths)
        if len(set(selected)) != len(selected):
            raise ValueError("duplicate requested object path")
        if any(path not in self._ids for path in selected):
            raise ValueError("unknown requested object path")
        selected = tuple(sorted(selected))
        # Static ground/terrain owners are spawn-once: NativeHost keeps their
        # identity world TM, and they have no SceneDataProvider publication row.
        selected = tuple(path for path in selected if path in self._rows)
        output = SceneDataFormat.Transform()
        provider_start = perf_counter_ns()
        if not self._provider.get_transforms(output, allow_passthrough=True):
            raise RuntimeError("provider did not publish supported transforms")
        timestamp = self._provider.backend.transforms_timestamp
        numpy_start = perf_counter_ns()
        source = output.transforms.numpy()
        packing_start = perf_counter_ns()
        if source.shape != (len(self._layout), 7) or tuple(self._provider.backend.transform_paths) != self._layout:
            raise RuntimeError("provider publication layout changed while sampling")
        rows = np.array([self._rows[path] for path in selected], dtype=np.intp)
        poses = source[rows] if len(selected) else np.zeros((0, 7), dtype=np.float32)
        if not np.isfinite(poses).all():
            raise ValueError("published pose must be finite")
        norms = np.sum(poses[:, 3:].astype(np.float64) ** 2, axis=1)
        if np.any(np.abs(norms - 1.0) > 1.0e-4):
            raise ValueError("published quaternion must be unit length; normalization is not implicit")
        frame = NativePoseFrame(
            paths=selected,
            ids=np.array([self._ids[path] for path in selected], dtype=np.int64),
            positions=np.array(poses[:, :3], dtype=np.float32, order="C", copy=True),
            quaternions=np.array(poses[:, 3:], dtype=np.float32, order="C", copy=True),
            provider_timestamp=timestamp,
        )
        packing_end = perf_counter_ns()
        self.last_observation = {
            "total_ns": packing_end - observation_start,
            "provider_get_ns": numpy_start - provider_start,
            "numpy_boundary_ns": packing_start - numpy_start,
            "packing_validation_ns": packing_end - packing_start,
            "device": str(output.transforms.device),
            "source_numpy_bytes": source.nbytes,
            "gather_copy_bytes": poses.nbytes,
            "output_copy_bytes": frame.positions.nbytes + frame.quaternions.nbytes,
            "output_bytes": frame.ids.nbytes + frame.positions.nbytes + frame.quaternions.nbytes,
            # rows, gathered poses, IDs, positions, quaternions; validation temporaries excluded.
            "known_array_allocations": 5,
            "allocation_total_unmeasured": True,
        }
        if self.capture_observation_source:
            self.last_observation_source = source
        return frame
