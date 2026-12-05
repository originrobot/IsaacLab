# Copyright (c) Contributors to the Open 3D Engine Project.
# SPDX-License-Identifier: Apache-2.0 OR MIT
"""O3DE Host-thread VisualMaterial writer (PTC-60/61/65).

Maps VisualMaterialBatch.material_paths (USD material paths) onto already-loaded
Atom material instances via a RobotMapping-derived path table, then writes
supported numeric channels through NativeHost.set_mapped_material_properties.

Supported channels (PTC-65 / PTC-64 contract):
- ``color`` -> Atom ``baseColor.color`` (linear RGB as provided; Atom linear
  interpretation remains unverified). Untextured: keep PTC-60 behavior. Textured:
  write color while keeping ``useTexture=true`` (Multiply tint×texture); never
  turn the texture off as a fake tint.
- ``roughness``: with roughness texture keep ``useTexture=true`` and write
  ``roughness.lowerBound=0`` / ``roughness.upperBound=value`` (NativeHost); without
  texture write ``roughness.factor`` only. ``metallic``: with metallic texture
  fail closed (no factor×map); without texture write ``metallic.factor``.
  Missing values are not invented. (PTC-68)

Unsupported channels fail closed. UV constants stay on the Load path.
``specular_level`` is not mapped to ``specularF0.factor``.

Timing: Host-thread synchronous; writer verifies via ``get_mapped_materials``
before returning without requiring an offscreen Tick / read_output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    from isaaclab.renderers.base_renderer import VisualMaterialBatch
    from isaaclab_o3de.scene_import.robot_mapping import RobotMapping

SUPPORTED_CHANNELS = frozenset({"color", "roughness", "metallic"})
# Channels that must fail if present in a batch (not silently skipped).
EXPLICITLY_UNSUPPORTED_CHANNELS = frozenset(
    {
        "specular",
        "specular_level",
        "emissive_color",
        "emissive_intensity",
        "opacity",
        "uv_scale",
        "uv_offset",
        "uv_rotate",
        "ior",
    }
)


@dataclass(frozen=True)
class AtomMaterialTarget:
    """One already-loaded Atom material slot addressable by NativeHost."""

    path: str
    visual_index: int
    slot: str


def build_visual_material_atom_targets(mapping: "RobotMapping") -> dict[str, tuple[AtomMaterialTarget, ...]]:
    """Join MaterialSpec.path / VisualSpec.material to Native (path, visual_index, slot).

    Session-harness descriptors use ``visual.prim_path`` as the mapped object path
    with ``visual_index`` ordered among VisualSpecs that share that prim_path.
    """
    from isaaclab_o3de.scene_import import robot_mapping as rm
    from isaaclab_o3de.scene_import.native_material_payload import iter_visual_specs

    by_prim: dict[str, list] = {}
    for visual in iter_visual_specs(mapping):
        prim = visual.prim_path
        if not prim:
            continue
        by_prim.setdefault(prim, []).append(visual)

    targets: dict[str, list[AtomMaterialTarget]] = {}
    for prim_path, visuals in by_prim.items():
        for visual_index, visual in enumerate(visuals):
            slots: list[tuple[str, str]] = []
            if visual.material:
                slots.append((rm.MESH_MATERIAL_SLOT, visual.material))
            for subset_name, mat_path in visual.subset_materials:
                slots.append((f"{rm.SUBSET_SLOT_PREFIX}{subset_name}", mat_path))
            for slot, mat_path in slots:
                targets.setdefault(mat_path, []).append(
                    AtomMaterialTarget(path=prim_path, visual_index=int(visual_index), slot=slot)
                )
    return {key: tuple(value) for key, value in targets.items()}


def _as_cpu_indices(values: Any) -> list[int]:
    """Accept None (full range marker), torch/wp/numpy arrays, or sequences of ints."""
    if values is None:
        return []
    if hasattr(values, "numpy"):
        try:
            import numpy as np

            arr = values.numpy()
            return [int(x) for x in np.asarray(arr).reshape(-1).tolist()]
        except Exception:
            pass
    if hasattr(values, "tolist"):
        flat = values.tolist()
        if isinstance(flat, list):
            out: list[int] = []
            for item in flat:
                if isinstance(item, list):
                    out.extend(int(x) for x in item)
                else:
                    out.append(int(item))
            return out
    if isinstance(values, (list, tuple)):
        return [int(x) for x in values]
    raise TypeError(f"unsupported index container type: {type(values)!r}")


def _color_close(actual: Any, expected: Sequence[float], *, tol: float = 1.0e-3) -> bool:
    if actual is None:
        return False
    if not isinstance(actual, (list, tuple)) or len(actual) < 3:
        return False
    return all(abs(float(a) - float(b)) <= tol for a, b in zip(actual[:3], expected[:3], strict=True))


def index_mapped_base_colors(materials_json: Mapping[str, Any]) -> dict[tuple[str, int, str], list[float] | None]:
    """Index get_mapped_materials visuals by (path, visual_index, slot) -> baseColor.color."""
    out: dict[tuple[str, int, str], list[float] | None] = {}
    for visual in materials_json.get("visuals", []) or []:
        path = visual.get("path")
        if not isinstance(path, str):
            continue
        visual_index = int(visual.get("visual_index", 0))
        for slot in visual.get("slots", []) or []:
            name = slot.get("slot")
            if not isinstance(name, str):
                continue
            color = slot.get("baseColor.color")
            out[(path, visual_index, name)] = list(color) if isinstance(color, (list, tuple)) else None
    return out


class O3DEVisualMaterialWriter:
    """Write supported VisualMaterialBatch channels to loaded Atom instances on the Host thread."""

    def __init__(
        self,
        batches: tuple["VisualMaterialBatch", ...],
        *,
        path_map: Mapping[str, Sequence[AtomMaterialTarget]],
        native_module: Any,
        textured_material_paths: frozenset[str] | set[str] | None = None,
        verify_before_return: bool = True,
        readback_tol: float = 1.0e-3,
    ) -> None:
        if native_module is None:
            raise RuntimeError("O3DEVisualMaterialWriter requires a live Native Host module")
        if not hasattr(native_module, "set_mapped_material_properties"):
            raise RuntimeError(
                "Native Host is missing set_mapped_material_properties; refusing to pretend writes succeed"
            )
        if verify_before_return and not hasattr(native_module, "get_mapped_materials"):
            raise RuntimeError(
                "Native Host is missing get_mapped_materials; cannot prove writes before next Tick/read_output"
            )
        if not path_map:
            raise RuntimeError(
                "visual_material path map is empty; material_paths cannot be resolved to Atom instances"
            )
        self._native = native_module
        self._path_map = {str(k): tuple(v) for k, v in path_map.items()}
        self._textured = frozenset(textured_material_paths or ())
        self._batches = {batch.channel: batch for batch in batches}
        self._closed = False
        self._verify_before_return = bool(verify_before_return)
        self._readback_tol = float(readback_tol)
        self.last_timing: dict[str, Any] | None = None

        for channel, batch in self._batches.items():
            if channel in EXPLICITLY_UNSUPPORTED_CHANNELS or channel not in SUPPORTED_CHANNELS:
                raise ValueError(
                    f"O3DE visual_material_writer does not support channel {channel!r}; "
                    "failing closed rather than silently ignoring the batch"
                )
            for material_path in batch.material_paths:
                if material_path not in self._path_map:
                    raise ValueError(
                        f"material_path {material_path!r} is not in the Atom path map after LoadMappedScene; "
                        "refusing to guess a target instance"
                    )

        # Resolve full-sync write plans once (path, visual_index, slot, material_row).
        self._color_plan: list[tuple[AtomMaterialTarget, int]] = []
        self._roughness_plan: list[tuple[AtomMaterialTarget, int]] = []
        self._metallic_plan: list[tuple[AtomMaterialTarget, int]] = []
        color = self._batches.get("color")
        if color is not None:
            for row, material_path in enumerate(color.material_paths):
                for target in self._path_map[material_path]:
                    self._color_plan.append((target, row))
        roughness = self._batches.get("roughness")
        if roughness is not None:
            for row, material_path in enumerate(roughness.material_paths):
                for target in self._path_map[material_path]:
                    self._roughness_plan.append((target, row))
        metallic = self._batches.get("metallic")
        if metallic is not None:
            for row, material_path in enumerate(metallic.material_paths):
                for target in self._path_map[material_path]:
                    self._metallic_plan.append((target, row))

    def _tick_count(self) -> int | None:
        if not hasattr(self._native, "tick_count"):
            return None
        try:
            return int(self._native.tick_count())
        except Exception:
            return None


    def _index_slots(self, materials_json: Mapping[str, Any]) -> dict[tuple[str, int, str], dict[str, Any]]:
        out: dict[tuple[str, int, str], dict[str, Any]] = {}
        for visual in materials_json.get("visuals", []) or []:
            path = visual.get("path")
            if not isinstance(path, str):
                continue
            visual_index = int(visual.get("visual_index", 0))
            for slot in visual.get("slots", []) or []:
                name = slot.get("slot")
                if not isinstance(name, str):
                    continue
                out[(path, visual_index, name)] = slot
        return out

    def _verify_writes_before_next_tick(
        self,
        writes: list[dict[str, Any]],
        *,
        expect_use_texture_true_for: set[tuple[str, int, str]] | None = None,
    ) -> dict[str, Any]:
        """Prove Atom already holds the written properties without requiring an offscreen Tick."""
        import json

        raw = self._native.get_mapped_materials()
        data = json.loads(raw)
        indexed = self._index_slots(data)
        checked = []
        expect_tex = expect_use_texture_true_for or set()
        for write in writes:
            key = (write["path"], int(write["visual_index"]), write["slot"])
            slot = indexed.get(key)
            if slot is None:
                raise RuntimeError(
                    f"O3DE visual_material_writer: post-write readback missing slot {key}; "
                    "failing closed rather than claiming the material was updated before next Tick/read_output"
                )
            entry: dict[str, Any] = {"key": list(key)}
            if "base_color" in write:
                found = slot.get("baseColor.color")
                expected = write["base_color"]
                if not _color_close(found, expected, tol=self._readback_tol):
                    raise RuntimeError(
                        "O3DE visual_material_writer: color write is not visible on Atom via "
                        f"get_mapped_materials before the next Tick/read_output for {key}: "
                        f"readback={found!r} expected={expected!r}. Failing closed."
                    )
                entry["baseColor.color"] = found
                if key in expect_tex:
                    use_tex = slot.get("baseColor.useTexture")
                    if use_tex is not True:
                        raise RuntimeError(
                            "O3DE visual_material_writer: textured color write must keep "
                            f"baseColor.useTexture=true for {key}; readback={use_tex!r}. "
                            "Refusing to turn the texture off as a fake tint."
                        )
                    entry["baseColor.useTexture"] = use_tex
            if "roughness" in write:
                expected_r = float(write["roughness"])
                rough_use = slot.get("roughness.useTexture")
                rough_map = slot.get("roughness.textureMap")
                textured_rough = rough_use is True and isinstance(rough_map, dict) and bool(
                    rough_map.get("asset_id")
                )
                if textured_rough:
                    found_lo = slot.get("roughness.lowerBound")
                    found_hi = slot.get("roughness.upperBound")
                    if found_lo is None or abs(float(found_lo) - 0.0) > self._readback_tol:
                        raise RuntimeError(
                            "O3DE visual_material_writer: textured roughness lowerBound not visible "
                            f"before next Tick for {key}: readback={found_lo!r} expected=0"
                        )
                    if found_hi is None or abs(float(found_hi) - expected_r) > self._readback_tol:
                        raise RuntimeError(
                            "O3DE visual_material_writer: textured roughness upperBound not visible "
                            f"before next Tick for {key}: readback={found_hi!r} expected={expected_r!r}"
                        )
                    if rough_use is not True:
                        raise RuntimeError(
                            "O3DE visual_material_writer: textured roughness must keep "
                            f"roughness.useTexture=true for {key}; readback={rough_use!r}"
                        )
                    entry["roughness.lowerBound"] = found_lo
                    entry["roughness.upperBound"] = found_hi
                    entry["roughness.useTexture"] = rough_use
                else:
                    found_r = slot.get("roughness.factor")
                    if found_r is None or abs(float(found_r) - expected_r) > self._readback_tol:
                        raise RuntimeError(
                            "O3DE visual_material_writer: roughness write not visible before next Tick "
                            f"for {key}: readback={found_r!r} expected={expected_r!r}"
                        )
                    entry["roughness.factor"] = found_r
            if "metallic" in write:
                metal_use = slot.get("metallic.useTexture")
                metal_map = slot.get("metallic.textureMap")
                textured_metal = metal_use is True and isinstance(metal_map, dict) and bool(
                    metal_map.get("asset_id")
                )
                if textured_metal:
                    raise RuntimeError(
                        "O3DE visual_material_writer: metallic texture is bound "
                        "(metallic.useTexture=true and metallic.textureMap valid); "
                        "runtime metallic write fail-closed — Atom MetallicInput has no "
                        "factor×texture or bounds. Not turning useTexture off. "
                        f"slot={key}"
                    )
                found_m = slot.get("metallic.factor")
                expected_m = float(write["metallic"])
                if found_m is None or abs(float(found_m) - expected_m) > self._readback_tol:
                    raise RuntimeError(
                        "O3DE visual_material_writer: metallic write not visible before next Tick "
                        f"for {key}: readback={found_m!r} expected={expected_m!r}"
                    )
                entry["metallic.factor"] = found_m
            checked.append(entry)
        return {
            "verified_via": "get_mapped_materials",
            "required_tick_for_property_visibility": False,
            "checked": checked,
            "source": data.get("source"),
            "generation": data.get("generation"),
        }

    def __call__(self, material_offsets: dict[str, Any] | None = None, env_ids: Any | None = None) -> None:
        if self._closed:
            raise RuntimeError("O3DEVisualMaterialWriter.close() already called")
        if material_offsets is None:
            selected_channels = set(self._batches)
            row_filter: dict[str, set[int] | None] = {channel: None for channel in selected_channels}
        else:
            selected_channels = set(material_offsets)
            row_filter = {}
            for channel, offsets in material_offsets.items():
                if channel not in self._batches:
                    raise ValueError(f"material_offsets refers to unknown channel {channel!r}")
                idxs = _as_cpu_indices(offsets)
                row_filter[channel] = set(idxs)
            for channel in selected_channels:
                if channel not in SUPPORTED_CHANNELS or channel in EXPLICITLY_UNSUPPORTED_CHANNELS:
                    raise ValueError(
                        f"O3DE visual_material_writer does not support channel {channel!r}; failing closed"
                    )

        # Merge per-target optional fields into one write entry dict keyed by target.
        merged: dict[tuple[str, int, str], dict[str, Any]] = {}
        expect_tex: set[tuple[str, int, str]] = set()

        if "color" in selected_channels:
            batch = self._batches["color"]
            allowed = row_filter.get("color")
            values = batch.values.detach().cpu().tolist()
            for target, row in self._color_plan:
                if allowed is not None and row not in allowed:
                    continue
                rgb = values[row]
                if not isinstance(rgb, (list, tuple)) or len(rgb) < 3:
                    raise ValueError(f"color row {row} must be an RGB triple, got {rgb!r}")
                key = (target.path, int(target.visual_index), target.slot)
                entry = merged.setdefault(
                    key,
                    {"path": target.path, "visual_index": target.visual_index, "slot": target.slot},
                )
                entry["base_color"] = [float(rgb[0]), float(rgb[1]), float(rgb[2])]
                # Mark textured targets so Native keeps useTexture=true; verify after write.
                # material_paths row maps to USD material path via color batch.
                mat_path = batch.material_paths[row]
                if mat_path in self._textured:
                    expect_tex.add(key)

        if "roughness" in selected_channels:
            batch = self._batches["roughness"]
            allowed = row_filter.get("roughness")
            values = batch.values.detach().cpu().tolist()
            for target, row in self._roughness_plan:
                if allowed is not None and row not in allowed:
                    continue
                val = values[row]
                if isinstance(val, (list, tuple)):
                    if len(val) != 1:
                        raise ValueError(f"roughness row {row} must be a scalar, got {val!r}")
                    val = val[0]
                key = (target.path, int(target.visual_index), target.slot)
                entry = merged.setdefault(
                    key,
                    {"path": target.path, "visual_index": target.visual_index, "slot": target.slot},
                )
                entry["roughness"] = float(val)

        if "metallic" in selected_channels:
            batch = self._batches["metallic"]
            allowed = row_filter.get("metallic")
            values = batch.values.detach().cpu().tolist()
            for target, row in self._metallic_plan:
                if allowed is not None and row not in allowed:
                    continue
                val = values[row]
                if isinstance(val, (list, tuple)):
                    if len(val) != 1:
                        raise ValueError(f"metallic row {row} must be a scalar, got {val!r}")
                    val = val[0]
                key = (target.path, int(target.visual_index), target.slot)
                entry = merged.setdefault(
                    key,
                    {"path": target.path, "visual_index": target.visual_index, "slot": target.slot},
                )
                entry["metallic"] = float(val)

        writes = list(merged.values())
        if not writes:
            self.last_timing = {
                "writes": 0,
                "tick_count_before": self._tick_count(),
                "tick_count_after_set": self._tick_count(),
                "pre_tick_readback_verified": None,
            }
            return

        import json

        tick_before = self._tick_count()
                # PTC-68: fail closed before native if any write targets a metallic-textured slot.
        if any("metallic" in w for w in writes):
            import json as _json_pre
            pre = _json_pre.loads(self._native.get_mapped_materials())
            indexed_pre = self._index_slots(pre)
            for w in writes:
                if "metallic" not in w:
                    continue
                key = (w["path"], int(w["visual_index"]), w["slot"])
                slot = indexed_pre.get(key) or {}
                metal_use = slot.get("metallic.useTexture")
                metal_map = slot.get("metallic.textureMap")
                if metal_use is True and isinstance(metal_map, dict) and bool(metal_map.get("asset_id")):
                    raise RuntimeError(
                        "O3DE visual_material_writer: metallic texture is bound "
                        "(metallic.useTexture=true and metallic.textureMap valid); "
                        "runtime metallic write fail-closed — Atom MetallicInput has no "
                        "factor×texture or bounds. Not turning useTexture off. "
                        f"slot={key}"
                    )

        payload = {"writes": writes}
        self._native.set_mapped_material_properties(json.dumps(payload, separators=(",", ":"), allow_nan=False))
        tick_after_set = self._tick_count()

        verify_info = None
        if self._verify_before_return:
            verify_info = self._verify_writes_before_next_tick(writes, expect_use_texture_true_for=expect_tex)
        tick_after_verify = self._tick_count()

        self.last_timing = {
            "writes": len(writes),
            "tick_count_before": tick_before,
            "tick_count_after_set": tick_after_set,
            "tick_count_after_verify": tick_after_verify,
            "writer_did_not_require_tick_for_visibility": True,
            "pre_tick_readback_verified": verify_info,
            "textured_color_keys_kept_use_texture_true": [list(k) for k in sorted(expect_tex)],
            "note_zh": "属性在 set_mapped 返回后即可经 get_mapped_materials 读到；不等待下一次离屏 Tick/read_output。有贴图 color 保持 useTexture=true。",
        }

    def close(self) -> None:
        self._closed = True
        self._native = None
        self._path_map = {}
        self._batches = {}
        self._color_plan = []
        self._roughness_plan = []
        self._metallic_plan = []
