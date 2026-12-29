# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Read-only USD stage helpers for the physics validator."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from pxr import Sdf, Usd, UsdGeom, UsdPhysics


class StageOpenError(RuntimeError):
    """Raised when a USD file cannot be opened read-only."""


def open_stage_readonly(path: str | Path) -> Usd.Stage:
    """Open a USD stage without requesting write permission.

    Args:
        path: Filesystem path to a ``.usd``, ``.usda``, or ``.usdc`` file.

    Returns:
        The opened stage.

    Raises:
        StageOpenError: If the path is missing or USD cannot open the layer.
    """
    resolved = Path(path)
    if not resolved.is_file():
        raise StageOpenError(f"USD 文件不存在: {resolved}")
    try:
        stage = Usd.Stage.Open(str(resolved), load=Usd.Stage.LoadAll)
    except Exception as exc:  # pxr raises Tf.ErrorException for invalid layers
        raise StageOpenError(f"无法只读打开 USD: {resolved}: {exc}") from exc
    if stage is None:
        raise StageOpenError(f"无法只读打开 USD: {resolved}")
    return stage


def iter_prims(stage: Usd.Stage):
    """Yield every prim, including instance proxies."""
    return stage.Traverse(Usd.TraverseInstanceProxies())


def is_extension_attr(name: str) -> bool:
    """Return whether an attribute belongs to a fidelity-preserved extension namespace."""
    return name.startswith("physx") or name.startswith("mjc:") or name.startswith("newton:")


def to_jsonable(value: Any) -> Any:
    """Convert USD / Python values into JSON-serializable data."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return str(value)
    if hasattr(value, "GetReal") and hasattr(value, "GetImaginary"):
        imaginary = value.GetImaginary()
        return [float(value.GetReal()), float(imaginary[0]), float(imaginary[1]), float(imaginary[2])]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Sdf.Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if hasattr(value, "pathString"):
        return str(value.pathString)
    try:
        iterator = iter(value)
    except TypeError:
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        return list(value)
    try:
        return [to_jsonable(item) for item in iterator]
    except Exception:
        return str(value)


def attr_record(attr: Usd.Attribute) -> dict[str, Any]:
    """Describe one attribute without authoring any opinion."""
    authored = bool(attr.HasAuthoredValue())
    value = attr.Get() if attr.HasValue() else None
    return {
        "name": attr.GetName(),
        "type": str(attr.GetTypeName()),
        "authored": authored,
        "value": to_jsonable(value),
    }


def relationship_targets(prim: Usd.Prim, name: str) -> list[str]:
    """Return relationship targets as path strings."""
    rel = prim.GetRelationship(name)
    if not rel:
        return []
    return [str(target) for target in rel.GetTargets()]


def stage_metadata(stage: Usd.Stage) -> dict[str, Any]:
    """Collect certified stage-level units and identity metadata."""
    default_prim = stage.GetDefaultPrim()
    return {
        "metersPerUnit": float(UsdGeom.GetStageMetersPerUnit(stage)),
        "kilogramsPerUnit": float(UsdPhysics.GetStageKilogramsPerUnit(stage)),
        "upAxis": str(UsdGeom.GetStageUpAxis(stage)),
        "defaultPrim": default_prim.GetName() if default_prim and default_prim.IsValid() else None,
        "rootLayer": stage.GetRootLayer().identifier,
    }


def collect_shadowed_opinions(prim: Usd.Prim) -> list[dict[str, Any]]:
    """List weaker property opinions hidden by a stronger composed value."""
    records: list[dict[str, Any]] = []
    for attr in prim.GetAttributes():
        stack = attr.GetPropertyStack(Usd.TimeCode.Default())
        if len(stack) < 2:
            continue
        strongest = stack[0]
        for spec in stack[1:]:
            records.append(
                {
                    "path": str(prim.GetPath()),
                    "name": attr.GetName(),
                    "composed_value": to_jsonable(attr.Get()) if attr.HasValue() else None,
                    "strongest_layer": strongest.layer.identifier,
                    "shadowed_layer": spec.layer.identifier,
                    "value": to_jsonable(spec.default) if spec.HasDefaultValue() else None,
                }
            )
    return records


def collect_composition(stage: Usd.Stage) -> dict[str, Any]:
    """Detect composition arcs that decision 12B treats as structure changes."""
    instanceable: list[str] = []
    references: list[dict[str, Any]] = []
    payloads: list[dict[str, Any]] = []
    variants: list[dict[str, Any]] = []
    for prim in iter_prims(stage):
        path = str(prim.GetPath())
        if prim.IsInstanceable() or prim.IsInstance():
            instanceable.append(path)
        if prim.HasAuthoredReferences():
            references.append({"path": path, "authored": True})
        if prim.HasAuthoredPayloads():
            payloads.append({"path": path, "authored": True})
        variant_sets = prim.GetVariantSets()
        names = list(variant_sets.GetNames())
        if names:
            selections = {name: variant_sets.GetVariantSet(name).GetVariantSelection() for name in names}
            variants.append({"path": path, "sets": names, "selections": selections})
    return {
        "has_instanceable": bool(instanceable),
        "has_references": bool(references),
        "has_payloads": bool(payloads),
        "has_variants": bool(variants),
        "instanceable": instanceable,
        "references": references,
        "payloads": payloads,
        "variants": variants,
    }
