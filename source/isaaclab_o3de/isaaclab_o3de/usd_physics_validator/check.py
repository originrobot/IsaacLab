# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit, mass, drive-conversion, and four-layer capability checks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from isaaclab_o3de.usd_physics_validator.inventory import inventory_usd

_DEG_TO_RAD = math.pi / 180.0
_CERTIFIED_APPROXIMATIONS = {
    "none",
    "convexdecomposition",
    "convexhull",
    "boundingsphere",
    "boundingcube",
    "meshsimplification",
}

# Grades follow the 2026-12-28 plan. This round never assigns F3.
_FIELD_GRADES = (
    {"field": "physics:mass", "grade": "F2", "usd": True, "newton": True, "mjwarp": True, "training": "unknown"},
    {"field": "physics:density", "grade": "F1", "usd": True, "newton": True, "mjwarp": True, "training": "unknown"},
    {"field": "physics:centerOfMass", "grade": "F1", "usd": True, "newton": True, "mjwarp": True, "training": "unknown"},
    {
        "field": "physics:diagonalInertia",
        "grade": "F1",
        "usd": True,
        "newton": True,
        "mjwarp": True,
        "training": "unknown",
    },
    {"field": "physics:principalAxes", "grade": "F1", "usd": True, "newton": True, "mjwarp": True, "training": "unknown"},
    {
        "field": "physics:collisionEnabled",
        "grade": "F2",
        "usd": True,
        "newton": True,
        "mjwarp": True,
        "training": "unknown",
    },
    {
        "field": "physics:dynamicFriction",
        "grade": "F2",
        "usd": True,
        "newton": True,
        "mjwarp": True,
        "training": "unknown",
    },
    {
        "field": "revolute/prismatic limits",
        "grade": "F2",
        "usd": True,
        "newton": True,
        "mjwarp": True,
        "training": "unknown",
    },
    {
        "field": "drive stiffness/damping",
        "grade": "F2",
        "usd": True,
        "newton": True,
        "mjwarp": True,
        "training": "unknown",
    },
    {
        "field": "physx*/mjc:*/newton:*",
        "grade": "F0",
        "usd": True,
        "newton": "partial",
        "mjwarp": "partial",
        "training": "unknown",
    },
    {
        "field": "physxJoint:maxJointVelocity",
        "grade": "F1",
        "usd": True,
        "newton": True,
        "mjwarp": False,
        "training": "unknown",
    },
    {
        "field": "PhysicsDistanceJoint",
        "grade": "F0",
        "usd": True,
        "newton": True,
        "mjwarp": False,
        "training": "unknown",
    },
    {
        "field": "physics:gravityMagnitude",
        "grade": "F1",
        "usd": True,
        "newton": True,
        "mjwarp": True,
        "training": "cfg_overrides_by_default",
    },
)


def _finding(code: str, severity: str, message: str, **extra: Any) -> dict[str, Any]:
    record = {"code": code, "severity": severity, "message": message}
    record.update(extra)
    return record


def _as_float_list(value: Any) -> list[float] | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, (list, tuple)):
        try:
            return [float(item) for item in value]
        except (TypeError, ValueError):
            return None
    return None


def check_usd(path: str | Path) -> dict[str, Any]:
    """Run read-only unit, mass, conversion, and capability checks.

    Args:
        path: USD file to inspect.

    Returns:
        Check report. Training effect stays ``unknown`` without a training config.
    """
    inventory = inventory_usd(path)
    findings: list[dict[str, Any]] = []
    stage = inventory["stage"]

    if stage["upAxis"] != "Z":
        findings.append(
            _finding(
                "UNIT_UP_AXIS",
                "warning",
                f"第一阶段只认证 Z-up，当前 upAxis={stage['upAxis']}",
                value=stage["upAxis"],
            )
        )
    if not math.isclose(float(stage["metersPerUnit"]), 1.0):
        findings.append(
            _finding(
                "UNIT_METERS_PER_UNIT",
                "warning",
                f"第一阶段只认证 metersPerUnit=1.0，当前为 {stage['metersPerUnit']}",
                value=stage["metersPerUnit"],
            )
        )
    if not math.isclose(float(stage["kilogramsPerUnit"]), 1.0):
        findings.append(
            _finding(
                "UNIT_KILOGRAMS_PER_UNIT",
                "warning",
                f"第一阶段只认证 kilogramsPerUnit=1.0，当前为 {stage['kilogramsPerUnit']}",
                value=stage["kilogramsPerUnit"],
            )
        )

    for mass in inventory["masses"]:
        mass_value = mass.get("mass")
        density_value = mass.get("density")
        if mass.get("mass_authored") and mass_value is not None and float(mass_value) < 0.0:
            findings.append(
                _finding("MASS_NEGATIVE", "error", f"{mass['path']} 质量为负: {mass_value}", path=mass["path"])
            )
        if mass.get("density_authored") and density_value is not None and float(density_value) < 0.0:
            findings.append(
                _finding(
                    "DENSITY_NEGATIVE",
                    "error",
                    f"{mass['path']} 密度为负: {density_value}",
                    path=mass["path"],
                )
            )
        if mass.get("mass_authored") and mass.get("density_authored"):
            findings.append(
                _finding(
                    "MASS_DENSITY_COUPLED",
                    "warning",
                    f"{mass['path']} 同时给出 mass 与 density，质量和体积耦合需人工确认",
                    path=mass["path"],
                )
            )
        inertia = _as_float_list(mass.get("diagonalInertia"))
        if mass.get("diagonalInertia_authored") and inertia is not None:
            if any(component <= 0.0 for component in inertia):
                findings.append(
                    _finding(
                        "INERTIA_NON_POSITIVE",
                        "error",
                        f"{mass['path']} 对角惯量含零或负值: {inertia}",
                        path=mass["path"],
                    )
                )

    conversions: list[dict[str, Any]] = []
    for joint in inventory["joints"]:
        if joint["type"] == "PhysicsDistanceJoint":
            findings.append(
                _finding(
                    "MJWARP_DISTANCE_JOINT",
                    "warning",
                    f"{joint['path']} 是 Distance Joint：Newton 可建，MJWarp 不支持 DISTANCE/ROD",
                    path=joint["path"],
                    usd_expressible=True,
                    newton_parsed=True,
                    mjwarp_executed=False,
                    training_effect="unknown",
                )
            )
        if joint["type"] == "PhysicsRevoluteJoint" or any(drive["name"] == "angular" for drive in joint["drives"]):
            for drive in joint["drives"]:
                if drive["name"] != "angular":
                    continue
                stiffness = drive.get("stiffness")
                damping = drive.get("damping")
                target = drive.get("targetPosition")
                conversions.append(
                    {
                        "path": joint["path"],
                        "drive": "angular",
                        "usd_unit": "degree",
                        "stiffness_usd_per_degree": stiffness,
                        "damping_usd_per_degree": damping,
                        "targetPosition_usd_degree": target,
                        "stiffness_si_per_radian": None if stiffness is None else float(stiffness) / _DEG_TO_RAD,
                        "damping_si_per_radian": None if damping is None else float(damping) / _DEG_TO_RAD,
                        "targetPosition_si_radian": None if target is None else float(target) * _DEG_TO_RAD,
                        "isaaclab_write_rule": "SI[N·m/rad] * π/180 -> USD[N·m/deg]",
                        "newton_revolute_read_rule": "USD gain / (DegreesToRadian / scaling)",
                        "newton_d6_read_rule": "USD gain / DegreesToRadian / scaling",
                        "revolute_vs_d6_scaling_note": (
                            "scaling≠1 时 Revolute 与 D6 角向 Drive 换算方向不同，不能把 Revolute 规则推广到 D6"
                        ),
                    }
                )
        for drive in joint["drives"]:
            if joint["type"] == "PhysicsJoint" and drive:
                findings.append(
                    _finding(
                        "MJWARP_FREE_JOINT_DRIVE",
                        "warning",
                        f"{joint['path']} 若被解析为 Free Joint，MJWarp 会静默忽略 Drive target",
                        path=joint["path"],
                        training_effect="unknown",
                    )
                )

    for item in inventory["extension_attributes"]:
        if item["name"] == "physxJoint:maxJointVelocity" or item["name"].endswith("maxJointVelocity"):
            findings.append(
                _finding(
                    "MJWARP_MAX_JOINT_VELOCITY",
                    "warning",
                    f"{item['path']} 的 {item['name']} 可被 Newton 读入，但 MJWarp 不支持并会丢弃",
                    path=item["path"],
                    value=item.get("value"),
                    usd_expressible=True,
                    newton_parsed=True,
                    mjwarp_executed=False,
                    training_effect="unknown",
                )
            )
        if item["name"] in {
            "physxCollision:contactOffset",
            "physxCollision:restOffset",
            "newton:contactMargin",
            "newton:contactGap",
        }:
            findings.append(
                _finding(
                    "MJWARP_CONTACT_MARGIN_MAY_ZERO",
                    "warning",
                    f"{item['path']} 的 {item['name']} 可能在默认 NATIVECCD/MULTICCD 路径被清零",
                    path=item["path"],
                    training_effect="unknown",
                )
            )

    for collider in inventory["colliders"]:
        approximation = collider.get("approximation")
        if approximation is None:
            continue
        token = str(approximation).lower()
        if token not in _CERTIFIED_APPROXIMATIONS:
            findings.append(
                _finding(
                    "APPROXIMATION_UNSUPPORTED",
                    "warning",
                    f"{collider['path']} 的 physics:approximation={approximation!r} 不在本机支持列表",
                    path=collider["path"],
                    value=approximation,
                    training_effect="unknown",
                )
            )

    findings.append(
        _finding(
            "USD_GRAVITY_CFG_AUTHORITY",
            "info",
            "允许保存 USD Scene 重力，但默认训练路径以 SimulationCfg.gravity / dt 为准，USD 重力与步长会被覆盖",
            decision="9B",
            training_effect="unknown",
        )
    )

    has_error = any(item["severity"] == "error" for item in findings)
    return {
        "ok": not has_error,
        "command": "check",
        "path": str(Path(path)),
        "stage": stage,
        "findings": findings,
        "angular_drive_conversions": conversions,
        "field_grades": list(_FIELD_GRADES),
        "training_effect": "unknown",
        "training_effect_note": "没有训练配置上下文时，不得把 USD 保存成功等同于训练实际生效",
        "readonly": True,
        "exit_code": 1 if has_error else 0,
        "inventory_counts": {
            "rigid_bodies": len(inventory["rigid_bodies"]),
            "joints": len(inventory["joints"]),
            "colliders": len(inventory["colliders"]),
        },
    }
