# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Semantic physics diff and extension-attribute fidelity checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from isaaclab_o3de.usd_physics_validator.inventory import inventory_usd


def _index_extension(report: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(item["path"], item["name"]): item for item in report["extension_attributes"]}


def _index_physics_attrs(report: dict[str, Any]) -> dict[tuple[str, str], Any]:
    indexed: dict[tuple[str, str], Any] = {}
    for body in report["rigid_bodies"]:
        indexed[(body["path"], "rigidBodyEnabled")] = body.get("rigidBodyEnabled")
        indexed[(body["path"], "kinematicEnabled")] = body.get("kinematicEnabled")
    for mass in report["masses"]:
        for key in ("mass", "density", "centerOfMass", "diagonalInertia", "principalAxes"):
            indexed[(mass["path"], f"physics:{key}")] = mass.get(key)
    for collider in report["colliders"]:
        indexed[(collider["path"], "physics:collisionEnabled")] = collider.get("collisionEnabled")
        indexed[(collider["path"], "physics:approximation")] = collider.get("approximation")
    for joint in report["joints"]:
        indexed[(joint["path"], "jointType")] = joint.get("type")
        indexed[(joint["path"], "physics:lowerLimit")] = joint.get("lowerLimit")
        indexed[(joint["path"], "physics:upperLimit")] = joint.get("upperLimit")
        for drive in joint.get("drives", []):
            prefix = f"drive:{drive['name']}"
            for key in ("type", "maxForce", "targetPosition", "targetVelocity", "stiffness", "damping"):
                indexed[(joint["path"], f"{prefix}:{key}")] = drive.get(key)
    for material in report["materials"]:
        for key in ("dynamicFriction", "staticFriction", "restitution", "density"):
            indexed[(material["path"], f"physics:{key}")] = material.get(key)
    for item in report["extension_attributes"]:
        indexed[(item["path"], item["name"])] = item.get("value")
    return indexed


def _values_equal(left: Any, right: Any) -> bool:
    if left == right:
        return True
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        try:
            left_f = float(left)
            right_f = float(right)
        except (TypeError, ValueError):
            return False
        if left_f == right_f:
            return True
        return abs(left_f - right_f) <= 1e-9
    return False


def diff_usd(before: str | Path, after: str | Path) -> dict[str, Any]:
    """Compare composed physics between a backup USD and a later USD.

    Args:
        before: Pre-edit USD path.
        after: Post-edit USD path.

    Returns:
        Semantic diff report. ``exit_code`` is non-zero on fidelity failure.
    """
    before_report = inventory_usd(before)
    after_report = inventory_usd(after)
    before_attrs = _index_physics_attrs(before_report)
    after_attrs = _index_physics_attrs(after_report)

    added: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    modified: list[dict[str, Any]] = []

    for key, value in after_attrs.items():
        if key not in before_attrs:
            added.append({"path": key[0], "name": key[1], "value": value})
        elif not _values_equal(before_attrs[key], value):
            modified.append(
                {"path": key[0], "name": key[1], "before": before_attrs[key], "after": value}
            )
    for key, value in before_attrs.items():
        if key not in after_attrs:
            removed.append({"path": key[0], "name": key[1], "value": value})

    before_ext = _index_extension(before_report)
    after_ext = _index_extension(after_report)
    lost: list[dict[str, Any]] = []
    changed: list[dict[str, Any]] = []
    for key, item in before_ext.items():
        if key not in after_ext:
            lost.append({"path": key[0], "name": key[1], "before": item.get("value")})
            continue
        after_item = after_ext[key]
        if not _values_equal(item.get("value"), after_item.get("value")):
            changed.append(
                {
                    "path": key[0],
                    "name": key[1],
                    "before": item.get("value"),
                    "after": after_item.get("value"),
                }
            )

    composition_changes: list[dict[str, Any]] = []
    for field in ("defaultPrim", "metersPerUnit", "kilogramsPerUnit", "upAxis"):
        if before_report["stage"].get(field) != after_report["stage"].get(field):
            composition_changes.append(
                {
                    "field": field,
                    "before": before_report["stage"].get(field),
                    "after": after_report["stage"].get(field),
                }
            )
    for field in ("instanceable", "references", "payloads", "variants"):
        if before_report["composition"].get(field) != after_report["composition"].get(field):
            composition_changes.append(
                {
                    "field": field,
                    "before": before_report["composition"].get(field),
                    "after": after_report["composition"].get(field),
                    "decision": "12B",
                }
            )

    fidelity_ok = not lost and not changed
    exit_code = 0 if fidelity_ok else 1
    return {
        "ok": fidelity_ok,
        "command": "diff",
        "before": str(Path(before)),
        "after": str(Path(after)),
        "added": added,
        "removed": removed,
        "modified": modified,
        "shadowed_opinions": {
            "before": before_report["shadowed_opinions"],
            "after": after_report["shadowed_opinions"],
        },
        "fidelity": {
            "ok": fidelity_ok,
            "lost": lost,
            "changed": changed,
            "policy": "physx*/mjc:*/newton:* 默认只读，丢失或变化判为保真失败",
        },
        "composition_changes": composition_changes,
        "readonly": True,
        "exit_code": exit_code,
    }
