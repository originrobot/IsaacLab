"""R00 / PTC-26 author-side diagnostic: freeze the live isaaclabempty Pass tree.

This test only calls tick(); it never calls env.step, never starts a second Atom Host,
never requests request_frame_capture, and never treats a window screenshot or saved
image as a format assertion. New tests live in source/isaaclab_o3de/test/ (C4).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ENGINE = Path(r"C:\Users\cloud.jin\Workspace\o3de")
PROJECT = Path(r"C:\Users\cloud.jin\Workspace\IsaacLabO3DEProject-ptc17")
EVIDENCE = Path(r"C:\Users\cloud.jin\Workspace\tmp\r00_pass_tree_freeze_20261126")
TICK_BUDGET = 60


def _log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + message
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def _walk_passes(node: dict[str, Any] | None, acc: list[dict[str, Any]]) -> None:
    if not isinstance(node, dict):
        return
    acc.append(node)
    for child in node.get("children") or []:
        _walk_passes(child, acc)


def _iter_slots(tree: dict[str, Any]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for pipeline in tree.get("pipelines") or []:
        passes: list[dict[str, Any]] = []
        _walk_passes(pipeline.get("tree"), passes)
        for pas in passes:
            for binding in pas.get("bindings") or []:
                found.append(
                    {
                        "pipeline_id": pipeline.get("id"),
                        "root_pass_type": pipeline.get("root_pass_type"),
                        "root_pass_path": pipeline.get("root_pass_path"),
                        "pipeline_window_handle": pipeline.get("window_handle"),
                        "pipeline_settings": pipeline.get("pipeline_render_settings"),
                        "pass_name": pas.get("name"),
                        "pass_path": pas.get("path"),
                        "pass_hierarchy": pas.get("pass_hierarchy"),
                        "pass_type": pas.get("type"),
                        "template": pas.get("template"),
                        "enabled": pas.get("enabled"),
                        "is_resolve": pas.get("is_resolve"),
                        "is_swapchain_root": pas.get("is_swapchain_root"),
                        "is_render_to_texture": pas.get("is_render_to_texture"),
                        **binding,
                    }
                )
    return found


def _matches(slot: dict[str, Any], names: set[str]) -> bool:
    return str(slot.get("slot") or "") in names


def run_r00(evidence: Path = EVIDENCE) -> dict[str, Any]:
    evidence.mkdir(parents=True, exist_ok=True)
    log_path = evidence / "r00.log"
    if log_path.exists():
        log_path.unlink()
    _log(log_path, "R00 live pass-tree diagnostic start")
    _log(log_path, f"python={sys.executable} version={sys.version.replace(chr(10), ' ')}")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from isaaclab_o3de.native import (  # pylint: disable=import-outside-toplevel
        HOST_OUTPUT,
        PROFILE_BIN,
        ensure_curated_deps,
        load_native,
    )

    ensure_curated_deps()
    native = load_native()
    pyd = HOST_OUTPUT / "isaaclab_o3de_native.pyd"
    _log(log_path, f"pyd={pyd} exists={pyd.is_file()}")
    if not hasattr(native, "dump_live_pass_tree"):
        raise RuntimeError("native module is missing dump_live_pass_tree; rebuild IsaacLabBridge.NativeHost")

    # R2: attach if this process already has the singleton open; never Create on top of it.
    already_open = bool(native.is_open())
    created_here = False
    pid = os.getpid()
    result: dict[str, Any] = {
        "pid": pid,
        "already_open": already_open,
        "created_here": False,
        "used_request_frame_capture": False,
        "used_env_step": False,
        "tick_budget": TICK_BUDGET,
        "pyd": str(pyd),
    }
    try:
        if already_open:
            _log(log_path, "host already open in this process; attaching without Create")
            if native.pid() != pid:
                raise RuntimeError(f"attached host pid {native.pid()} != python pid {pid}")
        else:
            _log(log_path, "creating exclusive host for R00")
            native.create(
                engine_path=str(ENGINE),
                project_path=str(PROJECT),
                profile_bin_path=str(PROFILE_BIN),
                project_build_path="build/windows",
                log_path=str(evidence / "o3de_logs"),
            )
            created_here = True
            result["created_here"] = True
            if not native.is_open():
                raise RuntimeError("host did not open")
            if native.pid() != pid:
                raise RuntimeError(f"host pid {native.pid()} != python pid {pid}")
            if not native.level_requested():
                raise RuntimeError("LoadLevel isaaclabempty was not requested")

        ticks_before = int(native.tick_count())
        ticks_done = 0
        for _ in range(TICK_BUDGET):
            native.tick()
            ticks_done += 1
        _log(
            log_path,
            f"ticks_before={ticks_before} ticks_done={ticks_done} "
            f"tick_count={native.tick_count()} scene_ready={native.scene_ready()} "
            f"window={int(native.window_handle() or 0):#x}",
        )
        if int(native.tick_count()) < 1:
            raise RuntimeError("Tick did not advance; cannot dump a live Pass tree")

        raw = native.dump_live_pass_tree()
        if not isinstance(raw, str) or not raw.strip():
            raise RuntimeError("dump_live_pass_tree returned an empty result")
        tree = json.loads(raw)
        (evidence / "live_pass_tree.json").write_text(json.dumps(tree, indent=2), encoding="utf-8")
        (evidence / "live_pass_tree.raw.json").write_text(raw, encoding="utf-8")
        _log(log_path, f"dumped live tree bytes={len(raw)} pipelines={len(tree.get('pipelines') or [])}")

        slots = _iter_slots(tree)
        pipeline_outputs = [s for s in slots if _matches(s, {"PipelineOutput"})]
        root_outputs = [
            s
            for s in slots
            if _matches(s, {"Output"}) and (s.get("is_render_to_texture") or s.get("is_swapchain_root"))
        ]
        depth_linear = [s for s in slots if _matches(s, {"DepthLinear", "LinearDepth"})]
        depth_msaa = [s for s in slots if _matches(s, {"DepthMSAA"})]
        depth_resolved = [s for s in slots if _matches(s, {"Depth"})]

        def _desc(slot: dict[str, Any] | None) -> dict[str, Any] | None:
            if not slot:
                return None
            att = slot.get("attachment") or {}
            image = att.get("image_descriptor") or {}
            return {
                "pass_hierarchy": slot.get("pass_hierarchy"),
                "pass_path": slot.get("pass_path"),
                "slot": slot.get("slot"),
                "slot_type": slot.get("slot_type"),
                "width": image.get("width"),
                "height": image.get("height"),
                "format": image.get("format"),
                "sample_count": image.get("sample_count"),
                "is_resolve_pass": slot.get("is_resolve"),
                "lifetime": att.get("lifetime"),
                "size_source_kind": att.get("size_source_kind"),
                "size_source_detail": att.get("size_source_detail"),
                "size_source_path": att.get("size_source_path"),
                "get_size_from_pipeline": att.get("get_size_from_pipeline"),
                "pipeline_id": slot.get("pipeline_id"),
                "root_pass_type": slot.get("root_pass_type"),
                "pipeline_window_handle": slot.get("pipeline_window_handle"),
            }

        freeze = {
            "tick_count": tree.get("tick_count"),
            "viewport": {
                "width": tree.get("viewport_width"),
                "height": tree.get("viewport_height"),
            },
            "swapchain": tree.get("swapchain"),
            "current_pipeline_id": tree.get("current_pipeline_id"),
            "pipeline_count": len(tree.get("pipelines") or []),
            "pipeline_output": _desc(pipeline_outputs[0]) if pipeline_outputs else None,
            "root_output": _desc(root_outputs[0]) if root_outputs else None,
            "depth_linear": _desc(depth_linear[0]) if depth_linear else None,
            "depth_msaa": _desc(depth_msaa[0]) if depth_msaa else None,
            "depth_resolved": _desc(depth_resolved[0]) if depth_resolved else None,
            "color_clear_events": tree.get("color_clear_events") or [],
            "candidate_slots": tree.get("candidate_slots") or [],
        }
        (evidence / "freeze_summary.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")
        _log(log_path, "freeze_summary " + json.dumps(freeze, indent=2))

        if not (tree.get("pipelines") or []):
            raise RuntimeError("live dump contains no render pipelines")
        if not pipeline_outputs:
            raise RuntimeError("live Pass tree has no PipelineOutput slot")
        if not depth_linear:
            raise RuntimeError("live Pass tree has no DepthLinear/LinearDepth slot")

        color = freeze["pipeline_output"]
        depth = freeze["depth_linear"]
        if not color or not color.get("width") or not color.get("height") or not color.get("format"):
            raise RuntimeError(f"PipelineOutput descriptor is incomplete: {color}")
        if not depth or not depth.get("width") or not depth.get("height") or not depth.get("format"):
            raise RuntimeError(f"DepthLinear descriptor is incomplete: {depth}")
        if color["width"] != depth["width"] or color["height"] != depth["height"]:
            raise RuntimeError(
                f"Color/DepthLinear sizes differ: color={color['width']}x{color['height']} "
                f"depth={depth['width']}x{depth['height']}"
            )

        result["freeze"] = freeze
        result["ok"] = True
        (evidence / "r00_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        _log(log_path, "R00 author-side diagnostic finished")
        return result
    finally:
        if created_here:
            try:
                native.close()
                _log(log_path, f"closed host created by this test; is_open={native.is_open()}")
            except Exception as exc:  # noqa: BLE001
                _log(log_path, f"close failed: {exc}")


def test_r00_live_pass_tree_and_attachment_formats():
    run_r00()


if __name__ == "__main__":
    run_r00()
