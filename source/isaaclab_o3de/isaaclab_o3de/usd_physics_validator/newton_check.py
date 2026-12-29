# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Optional read-only Newton USD import verification."""

from __future__ import annotations

import contextlib
import io
import traceback
import warnings
from pathlib import Path
from typing import Any

from isaaclab_o3de.usd_physics_validator._stage import open_stage_readonly
from isaaclab_o3de.usd_physics_validator.inventory import inventory_usd


def newton_check_usd(path: str | Path) -> dict[str, Any]:
    """Import a USD asset with Newton ``ModelBuilder.add_usd`` without simulating.

    Args:
        path: USD file to inspect.

    Returns:
        Import summary. Failures keep the exception text instead of swallowing it.
    """
    inventory = inventory_usd(path)
    dropped_fields: list[dict[str, Any]] = []
    for item in inventory["extension_attributes"]:
        if item["name"].endswith("maxJointVelocity"):
            dropped_fields.append(
                {
                    "path": item["path"],
                    "name": item["name"],
                    "reason": "Newton 可读入 joint_velocity_limit，MJWarp 不支持该字段",
                }
            )
    for joint in inventory["joints"]:
        if joint["type"] == "PhysicsDistanceJoint":
            dropped_fields.append(
                {
                    "path": joint["path"],
                    "name": joint["type"],
                    "reason": "Newton 可建 Distance Joint，MJWarp 不支持 DISTANCE/ROD",
                }
            )

    captured: list[str] = []
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            import newton

            stage = open_stage_readonly(path)
            builder = newton.ModelBuilder()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = builder.add_usd(stage)
                captured = [str(item.message) for item in caught]
        import_log = (stdout_buf.getvalue() + stderr_buf.getvalue()).strip()
    except Exception as exc:
        import_log = (stdout_buf.getvalue() + stderr_buf.getvalue()).strip()
        missing_newton = isinstance(exc, ImportError)
        return {
            "ok": False,
            "command": "newton-check",
            "path": str(Path(path)),
            "error": f"无法导入 newton: {exc}" if missing_newton else f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "warnings": captured,
            "import_log": import_log,
            "fields_not_entering_mjwarp": dropped_fields,
            "readonly": True,
            "exit_code": 1,
        }

    path_maps = {}
    if isinstance(result, dict):
        path_maps = {
            "path_body_map": {str(key): value for key, value in result.get("path_body_map", {}).items()},
            "path_joint_map": {str(key): value for key, value in result.get("path_joint_map", {}).items()},
            "path_shape_map": {str(key): value for key, value in result.get("path_shape_map", {}).items()},
        }

    return {
        "ok": True,
        "command": "newton-check",
        "path": str(Path(path)),
        "body_count": int(builder.body_count),
        "joint_count": int(builder.joint_count),
        "shape_count": int(builder.shape_count),
        "warnings": captured,
        "import_log": import_log,
        "fields_not_entering_mjwarp": dropped_fields,
        "path_maps": path_maps,
        "training_effect": "unknown",
        "readonly": True,
        "exit_code": 0,
        "note": "本命令只做 add_usd 只读导入，不跑训练，也不证明训练实际生效",
    }
