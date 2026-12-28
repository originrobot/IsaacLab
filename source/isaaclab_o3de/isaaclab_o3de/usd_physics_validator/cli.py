# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Command-line entry for the read-only USD physics validator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from isaaclab_o3de.usd_physics_validator._stage import StageOpenError, to_jsonable
from isaaclab_o3de.usd_physics_validator.check import check_usd
from isaaclab_o3de.usd_physics_validator.diff import diff_usd
from isaaclab_o3de.usd_physics_validator.inventory import inventory_usd
from isaaclab_o3de.usd_physics_validator.newton_check import newton_check_usd


def _dump(report: dict[str, Any], output: str | None) -> None:
    text = json.dumps(to_jsonable(report), ensure_ascii=False, indent=2, allow_nan=False)
    if output:
        Path(output).write_text(text + "\n", encoding="utf-8")
    else:
        sys.stdout.write(text + "\n")


def _error_report(command: str, exc: Exception) -> dict[str, Any]:
    return {
        "ok": False,
        "command": command,
        "error": str(exc),
        "readonly": True,
        "exit_code": 1,
    }


def _run_all(usd_path: str, before: str | None) -> dict[str, Any]:
    inventory = inventory_usd(usd_path)
    check = check_usd(usd_path)
    newton_report = newton_check_usd(usd_path)
    diff_report = diff_usd(before, usd_path) if before else None
    exit_code = 0
    for part in (check, newton_report, diff_report):
        if part is None:
            continue
        exit_code = max(exit_code, int(part.get("exit_code", 0 if part.get("ok") else 1)))
    ok = exit_code == 0 and inventory.get("ok", False)
    return {
        "ok": ok,
        "command": "all",
        "path": usd_path,
        "inventory": inventory,
        "check": check,
        "newton_check": newton_report,
        "diff": diff_report,
        "readonly": True,
        "exit_code": exit_code,
        "training_effect": "unknown",
    }


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser."""
    parser = argparse.ArgumentParser(
        prog="python -m isaaclab_o3de.usd_physics_validator",
        description="离线只读 USD 物理校验、语义 Diff 与回归检查。不写回源文件。",
    )
    parser.add_argument("--output", help="可选 JSON 报告路径；默认写到标准输出")
    sub = parser.add_subparsers(dest="command", required=True)

    inventory = sub.add_parser("inventory", help="资产物理盘点")
    inventory.add_argument("usd")

    diff = sub.add_parser("diff", help="改前/改后语义 Diff 与扩展属性保真检查")
    diff.add_argument("before")
    diff.add_argument("after")

    check = sub.add_parser("check", help="单位、质量、Drive 换算与四层能力体检")
    check.add_argument("usd")

    newton = sub.add_parser("newton-check", help="Newton add_usd 只读导入验证")
    newton.add_argument("usd")

    all_cmd = sub.add_parser("all", help="依次运行 inventory / check / newton-check，可选 diff")
    all_cmd.add_argument("usd")
    all_cmd.add_argument("--before", help="改前备份 USD，提供后执行语义 Diff")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the validator CLI.

    Returns:
        ``0`` on success, non-zero on open failure, fidelity failure, or error-level findings.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "inventory":
            report = inventory_usd(args.usd)
            exit_code = 0
        elif args.command == "diff":
            report = diff_usd(args.before, args.after)
            exit_code = int(report.get("exit_code", 0))
        elif args.command == "check":
            report = check_usd(args.usd)
            exit_code = int(report.get("exit_code", 0))
        elif args.command == "newton-check":
            report = newton_check_usd(args.usd)
            exit_code = int(report.get("exit_code", 0))
        elif args.command == "all":
            report = _run_all(args.usd, args.before)
            exit_code = int(report.get("exit_code", 0))
        else:
            parser.error(f"未知子命令: {args.command}")
            return 2
    except StageOpenError as exc:
        report = _error_report(args.command, exc)
        exit_code = 1
    except Exception as exc:
        report = _error_report(args.command, exc)
        report["error"] = f"{type(exc).__name__}: {exc}"
        exit_code = 1
    _dump(report, args.output)
    return exit_code
