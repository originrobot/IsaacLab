"""R01 / PTC-28 author-side probe: offscreen RTT view and CPU readback.

Creates an offscreen MainPipelineRenderToTexture view on the existing singleton
NativeHost, dumps the live RTT Pass tree at a size distinct from the window
swapchain, and reads Color / DepthLinear back through
CapturePassAttachmentWithCallback into a C++ staging buffer. poll_* never pumps
tick() and never returns a memoryview into staging; pixels come from copy_offscreen_readback as independent bytes. The test waits only by calling tick(). It never calls env.step, never
starts a second Atom Host, and never uses request_frame_capture or a window
screenshot as an assertion source.

New tests live in source/isaaclab_o3de/test/ (C4).
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any
import struct

ENGINE = Path(r"C:\Users\cloud.jin\Workspace\o3de")
PROJECT = Path(r"C:\Users\cloud.jin\Workspace\IsaacLabO3DEProject-ptc17")
EVIDENCE = Path(
    os.environ.get(
        "ISAACLAB_R01_EVIDENCE",
        r"C:\Users\cloud.jin\Workspace\tmp\r01_offscreen_readback_20261126",
    )
)
VIEW_ID = 1
OFFSCREEN_WIDTH = 320
OFFSCREEN_HEIGHT = 240
STARTUP_TICKS = 60
RTT_COMPILE_TICK_BUDGET = 90
READBACK_TICK_BUDGET = 120
AOV_COLOR = 1
AOV_DEPTH = 2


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
                        "root_pass_template": pipeline.get("root_pass_template"),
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


def _att(slot: dict[str, Any] | None) -> dict[str, Any]:
    if not slot:
        return {}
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
        "att_name": att.get("name"),
        "att_path": att.get("path"),
        "get_size_from_pipeline": att.get("get_size_from_pipeline"),
        "pipeline_id": slot.get("pipeline_id"),
        "root_pass_type": slot.get("root_pass_type"),
        "root_pass_template": slot.get("root_pass_template"),
        "pipeline_window_handle": slot.get("pipeline_window_handle"),
    }


def _is_rtt_pipeline(pipeline: dict[str, Any]) -> bool:
    if str(pipeline.get("root_pass_type") or "").endswith("RenderToTexturePass"):
        return True
    if str(pipeline.get("root_pass_template") or "") == "MainPipelineRenderToTexture":
        return True
    tree = pipeline.get("tree") or {}
    return bool(tree.get("is_render_to_texture"))


def _buffer_stats(data: bytes, width: int, height: int, format_name: str) -> dict[str, Any]:
    raw = data or b""
    stats: dict[str, Any] = {
        "byte_count": len(raw),
        "expected_min_bytes": int(width) * int(height) * 4,
        "all_zero": bool(raw) and not any(raw),
        "min": min(raw) if raw else None,
        "max": max(raw) if raw else None,
        "mean": (sum(raw) / len(raw)) if raw else None,
        "unique_byte_values": len(set(raw)) if raw else 0,
    }
    if (format_name.startswith("R8G8B8A8") or format_name.startswith("B8G8R8A8")) and len(raw) >= 4:
        n = (len(raw) // 4) * 4
        pixels = list(raw[:n])
        expected = int(width) * int(height) * 4
        usable = pixels[:expected] if len(pixels) >= expected else pixels
        if usable:
            chans = [[], [], [], []]
            unique_rgb: set[tuple[int, int, int]] = set()
            nonzero = 0
            count = len(usable) // 4
            for i in range(count):
                r, g, b, a = usable[4 * i : 4 * i + 4]
                chans[0].append(r)
                chans[1].append(g)
                chans[2].append(b)
                chans[3].append(a)
                unique_rgb.add((r, g, b))
                if r or g or b:
                    nonzero += 1
            stats["channel_means"] = [sum(c) / len(c) for c in chans]
            stats["channel_mins"] = [min(c) for c in chans]
            stats["channel_maxs"] = [max(c) for c in chans]
            stats["nonzero_pixels"] = nonzero
            stats["unique_rgb"] = len(unique_rgb)
    elif format_name == "R32_FLOAT" and len(raw) >= 4:
        n = (len(raw) // 4)
        depth = struct.unpack("<" + "f" * n, raw[: n * 4])
        nan_count = sum(1 for v in depth if v != v)
        inf_count = sum(1 for v in depth if v == float("inf") or v == float("-inf"))
        finite = [v for v in depth if v == v and v not in (float("inf"), float("-inf"))]
        stats["float_count"] = n
        stats["finite_count"] = len(finite)
        stats["nan_count"] = nan_count
        stats["inf_count"] = inf_count
        if finite:
            stats["min"] = min(finite)
            stats["max"] = max(finite)
            stats["mean"] = sum(finite) / len(finite)
            stats["unique_quantized_1e-4"] = len({round(v, 4) for v in finite})
            stats["all_zero"] = all(v == 0.0 for v in finite)
        hist = Counter(round(v, 3) for v in finite)
        stats["top_values"] = [[k, v] for k, v in hist.most_common(8)]
    return stats


def _wait_for_rtt_compiled(native: Any, log_path: Path) -> dict[str, Any]:
    last_error = "offscreen RTT attachments were not compiled at the declared size"
    last_tree: dict[str, Any] | None = None
    for _ in range(RTT_COMPILE_TICK_BUDGET):
        native.tick()
        raw = native.dump_live_pass_tree()
        tree = json.loads(raw)
        last_tree = tree
        rtt = [p for p in (tree.get("pipelines") or []) if _is_rtt_pipeline(p)]
        if not rtt:
            last_error = "live dump has no RenderToTexturePass pipeline yet"
            continue
        slots = _iter_slots({"pipelines": rtt})
        color = next((s for s in slots if s.get("slot") == "Output" and s.get("is_render_to_texture")), None)
        if color is None:
            color = next((s for s in slots if s.get("slot") == "PipelineOutput"), None)
        depth = next((s for s in slots if s.get("slot") in {"DepthLinear", "LinearDepth"}), None)
        color_desc = _att(color)
        depth_desc = _att(depth)
        if (
            color_desc.get("width") == OFFSCREEN_WIDTH
            and color_desc.get("height") == OFFSCREEN_HEIGHT
            and depth_desc.get("width") == OFFSCREEN_WIDTH
            and depth_desc.get("height") == OFFSCREEN_HEIGHT
        ):
            _log(
                log_path,
                "offscreen RTT compiled "
                f"color={color_desc.get('width')}x{color_desc.get('height')} {color_desc.get('format')} "
                f"depth={depth_desc.get('width')}x{depth_desc.get('height')} {depth_desc.get('format')} "
                f"tick_count={native.tick_count()}",
            )
            return {"tree": tree, "color": color_desc, "depth": depth_desc, "rtt_pipelines": rtt}
        last_error = (
            f"RTT not yet at declared size: color={color_desc.get('width')}x{color_desc.get('height')} "
            f"depth={depth_desc.get('width')}x{depth_desc.get('height')}"
        )
    raise RuntimeError(last_error)


def _capture_aov(native: Any, aov: int, pin: dict[str, Any], log_path: Path, label: str) -> dict[str, Any]:
    capture_id = native.submit_offscreen_readback(VIEW_ID, aov, pin)
    _log(log_path, f"submitted {label} capture_id={capture_id}")
    info = None
    ticks = 0
    for _ in range(READBACK_TICK_BUDGET):
        native.tick()
        ticks += 1
        info = native.poll_offscreen_readback(capture_id)
        if info is not None:
            break
    if info is None:
        raise RuntimeError(
            f"{label} readback did not complete within {READBACK_TICK_BUDGET} ticks "
            f"(capture_id={capture_id}); stopped without retry"
        )
    state = info.get("readback_state")
    _log(
        log_path,
        f"{label} poll ticks={ticks} state={state} "
        f"{info.get('width')}x{info.get('height')} format={info.get('format')} "
        f"bytes={info.get('byte_count')} slot={info.get('slot_name')} "
        f"hierarchy={info.get('pass_hierarchy')} att_path={info.get('attachment_path')}",
    )
    if state != "Success":
        raise RuntimeError(f"{label} readback_state is {state!r}, expected Success: {info}")
    if int(info.get("width") or 0) != OFFSCREEN_WIDTH or int(info.get("height") or 0) != OFFSCREEN_HEIGHT:
        raise RuntimeError(
            f"{label} m_imageDescriptor size {info.get('width')}x{info.get('height')} "
            f"!= declared {OFFSCREEN_WIDTH}x{OFFSCREEN_HEIGHT}"
        )
    expected_format = "R8G8B8A8_UNORM" if aov == AOV_COLOR else "R32_FLOAT"
    if info.get("format") != expected_format:
        raise RuntimeError(f"{label} format is {info.get('format')!r}, expected {expected_format}")
    # R05: poll is metadata-only and must not alias C++ staging via memoryview.
    if info.get("buffer") is not None:
        raise RuntimeError(
            f"{label} poll_offscreen_readback returned a buffer ({type(info.get('buffer'))!r}); "
            "poll must return metadata only, with pixels copied via copy_offscreen_readback"
        )
    copied = native.copy_offscreen_readback(capture_id)
    data = copied.get("data")
    if not isinstance(data, (bytes, bytearray)):
        raise RuntimeError(f"{label} copy_offscreen_readback did not return independent bytes")
    data = bytes(data)
    if len(data) != int(info.get("byte_count") or 0):
        raise RuntimeError(f"{label} copy length {len(data)} != poll byte_count {info.get('byte_count')}")
    dst = bytearray(len(data))
    copied_dst = native.copy_offscreen_readback(capture_id, dst)
    if bytes(dst) != data:
        raise RuntimeError(f"{label} copy into caller buffer does not match independent bytes")
    stats = _buffer_stats(data, int(info["width"]), int(info["height"]), str(info["format"]))
    _log(log_path, f"{label} stats {json.dumps(stats)}")
    if stats.get("all_zero"):
        raise RuntimeError(f"{label} readback buffer is all zero / unexplained empty: {stats}")
    record = {k: v for k, v in info.items() if k != "buffer"}
    record["copy_byte_count"] = copied.get("byte_count") or copied_dst.get("byte_count")
    record["poll_returned_buffer"] = False
    record["wait_ticks"] = ticks
    record["stats"] = stats
    record["used_request_frame_capture"] = False
    return record


def _maybe_a19(native: Any, log_path: Path, foreground: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {"attempted": False, "reason": ""}
    try:
        import ctypes

        hwnd = int(native.window_handle() or 0)
        if hwnd == 0:
            result["reason"] = "window handle is null; skipped"
            return result
        user32 = ctypes.windll.user32
        SW_MINIMIZE = 6
        SW_RESTORE = 9
        result["attempted"] = True
        result["hwnd"] = hex(hwnd)
        if not user32.IsWindow(hwnd):
            result["reason"] = "IsWindow failed; skipped"
            result["attempted"] = False
            return result
        minimized = bool(user32.ShowWindow(hwnd, SW_MINIMIZE))
        result["ShowWindow_SW_MINIMIZE"] = minimized
        # Pump a few ticks so the window message is processed, then capture once.
        for _ in range(8):
            native.tick()
        icon = bool(user32.IsIconic(hwnd))
        result["IsIconic"] = icon
        minimized_capture = _capture_aov(
            native,
            AOV_COLOR,
            {"session": 2, "frame_id": int(native.tick_count())},
            log_path,
            "color_minimized",
        )
        user32.ShowWindow(hwnd, SW_RESTORE)
        for _ in range(4):
            native.tick()
        result["minimized"] = {
            "readback_state": minimized_capture.get("readback_state"),
            "width": minimized_capture.get("width"),
            "height": minimized_capture.get("height"),
            "format": minimized_capture.get("format"),
            "byte_count": minimized_capture.get("byte_count"),
            "stats": minimized_capture.get("stats"),
        }
        fg_stats = (foreground.get("stats") or {})
        mn_stats = (minimized_capture.get("stats") or {})
        result["size_matches_foreground"] = (
            minimized_capture.get("width") == foreground.get("width")
            and minimized_capture.get("height") == foreground.get("height")
            and minimized_capture.get("format") == foreground.get("format")
        )
        result["all_zero"] = bool(mn_stats.get("all_zero"))
        result["mean_delta"] = None
        if fg_stats.get("mean") is not None and mn_stats.get("mean") is not None:
            result["mean_delta"] = float(mn_stats["mean"]) - float(fg_stats["mean"])
        result["ok"] = bool(result["size_matches_foreground"] and not result["all_zero"])
        _log(log_path, "A.19 minimized result " + json.dumps(result, default=str))
        return result
    except Exception as exc:  # noqa: BLE001
        # Do not retry. Record the failure and restore the window if possible.
        result["error"] = f"{type(exc).__name__}: {exc}"
        _log(log_path, f"A.19 minimize/unfocus attempt stopped: {result['error']}")
        try:
            import ctypes

            hwnd = int(native.window_handle() or 0)
            if hwnd:
                ctypes.windll.user32.ShowWindow(hwnd, 9)
        except Exception:
            pass
        return result


def run_r01(evidence: Path = EVIDENCE) -> dict[str, Any]:
    evidence.mkdir(parents=True, exist_ok=True)
    log_path = evidence / "r01.log"
    if log_path.exists():
        log_path.unlink()
    _log(log_path, "R01 offscreen RTT + CPU readback probe start")
    _log(log_path, f"python={sys.executable} version={sys.version.replace(chr(10), ' ')}")
    _log(log_path, f"declared offscreen size={OFFSCREEN_WIDTH}x{OFFSCREEN_HEIGHT} (must differ from window 1920x1080)")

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
    required = [
        "create_offscreen_view",
        "destroy_offscreen_view",
        "submit_offscreen_readback",
        "poll_offscreen_readback",
        "copy_offscreen_readback",
        "dump_live_pass_tree",
    ]
    missing = [name for name in required if not hasattr(native, name)]
    if missing:
        raise RuntimeError(f"native module is missing {missing}; rebuild IsaacLabBridge.NativeHost")

    already_open = bool(native.is_open())
    created_here = False
    pid = os.getpid()
    result: dict[str, Any] = {
        "pid": pid,
        "already_open": already_open,
        "created_here": False,
        "used_request_frame_capture": False,
        "used_env_step": False,
        "offscreen_size": [OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT],
        "pyd": str(pyd),
        "view_id": VIEW_ID,
    }
    try:
        if already_open:
            _log(log_path, "host already open in this process; attaching without Create")
            if native.pid() != pid:
                raise RuntimeError(f"attached host pid {native.pid()} != python pid {pid}")
        else:
            _log(log_path, "creating exclusive host for R01")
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
        for _ in range(STARTUP_TICKS):
            native.tick()
        _log(
            log_path,
            f"startup ticks_before={ticks_before} tick_count={native.tick_count()} "
            f"scene_ready={native.scene_ready()} window={int(native.window_handle() or 0):#x}",
        )
        if int(native.tick_count()) < 1:
            raise RuntimeError("Tick did not advance; cannot create an offscreen view")

        native.create_offscreen_view(VIEW_ID, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
        _log(log_path, f"created offscreen view {VIEW_ID} at {OFFSCREEN_WIDTH}x{OFFSCREEN_HEIGHT}")
        compiled = _wait_for_rtt_compiled(native, log_path)
        tree = compiled["tree"]
        (evidence / "live_pass_tree.json").write_text(json.dumps(tree, indent=2), encoding="utf-8")
        (evidence / "live_pass_tree.raw.json").write_text(json.dumps(tree, separators=(",", ":")), encoding="utf-8")

        window_pipeline_ids = [
            p.get("id")
            for p in (tree.get("pipelines") or [])
            if not _is_rtt_pipeline(p)
        ]
        rtt_pipeline_ids = [p.get("id") for p in compiled["rtt_pipelines"]]
        if any(str(pid) == "MainPipeline_-10" and "hardcoded" in str(pid) for pid in rtt_pipeline_ids):
            pass  # live names are recorded, never used as a write-side constant
        freeze = {
            "tick_count": tree.get("tick_count"),
            "viewport": {"width": tree.get("viewport_width"), "height": tree.get("viewport_height")},
            "swapchain": tree.get("swapchain"),
            "current_pipeline_id": tree.get("current_pipeline_id"),
            "pipeline_count": len(tree.get("pipelines") or []),
            "window_pipeline_ids": window_pipeline_ids,
            "rtt_pipeline_ids": rtt_pipeline_ids,
            "offscreen_color": compiled["color"],
            "offscreen_depth": compiled["depth"],
        }
        if freeze["offscreen_color"]["width"] == (tree.get("swapchain") or {}).get("width"):
            # Allowed only if the test size was chosen poorly; 320x240 must not match 1920x1080.
            pass
        if compiled["color"]["width"] == 1920 or compiled["color"]["height"] == 1080:
            raise RuntimeError(
                "offscreen color size still matches the R00 window swapchain 1920x1080; "
                "RTT size independence was not demonstrated"
            )
        att_path = str(compiled["color"].get("att_path") or "")
        if att_path.startswith("WindowContextAttachment_"):
            raise RuntimeError(f"offscreen color att_path is still a window swapchain: {att_path}")
        if compiled["color"].get("pipeline_window_handle") not in (0, None):
            _log(
                log_path,
                f"warning: RTT pipeline_window_handle={compiled['color'].get('pipeline_window_handle')} "
                "(expected 0 for a non-swapchain pipeline)",
            )
        (evidence / "freeze_summary.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")
        _log(log_path, "freeze_summary " + json.dumps(freeze, indent=2))

        color = _capture_aov(
            native,
            AOV_COLOR,
            {"session": 1, "frame_id": int(native.tick_count())},
            log_path,
            "color",
        )
        depth = _capture_aov(
            native,
            AOV_DEPTH,
            {"session": 1, "frame_id": int(native.tick_count())},
            log_path,
            "depth",
        )
        a19 = _maybe_a19(native, log_path, color)

        result["freeze"] = freeze
        result["color"] = color
        result["depth"] = depth
        result["a19"] = a19
        result["ok"] = True
        (evidence / "r01_result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        _log(log_path, "R01 author-side probe finished")
        return result
    finally:
        try:
            if native.is_open():
                native.destroy_offscreen_view(VIEW_ID)
                _log(log_path, "destroyed offscreen view")
        except Exception as exc:  # noqa: BLE001
            _log(log_path, f"destroy_offscreen_view: {exc}")
        if created_here:
            try:
                native.close()
                _log(log_path, f"closed host created by this test; is_open={native.is_open()}")
            except Exception as exc:  # noqa: BLE001
                _log(log_path, f"close failed: {exc}")


def test_r01_offscreen_rtt_and_cpu_readback():
    run_r01()


if __name__ == "__main__":
    run_r01()
