"""R04 / PTC-31 author-side probe: A.19 focus/minimize and A.6 true headless.

Two dimensions, always in separate subprocesses (R05: Close()+Create() in the
same process crashes). Tests live in source/isaaclab_o3de/test/ (C4). The
probe only calls tick() (never env.step), never starts a second Atom Host, and
never uses request_frame_capture or a window screenshot as an assertion source.

A.19 compares offscreen Color/DepthLinear readbacks in a Cartpole scene under
(a) foreground focus, (b) unfocused but not minimized, (c) minimized.

A.6 exercises create_window=False / headless_probe=True, which uses O3DE
GameApplication console-mode + --rhi=dx12 (not NullRHI, not SetHeadless(true),
and not a hidden HWND). L4 requires all three of: no default HWND / no visible
game window, offscreen size not taken from a swapchain, and
CapturePassAttachmentWithCallback still returning a memory buffer. CanCapture()
alone cannot close A.6. A hidden HWND is never reported as true headless.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import time
import traceback
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

ENGINE = Path(r"C:\Users\cloud.jin\Workspace\o3de")
PROJECT = Path(r"C:\Users\cloud.jin\Workspace\IsaacLabO3DEProject-ptc17")
MAPPING_JSON = PROJECT / "mappings_v2.7" / "cartpole.json"
CARTPOLE_PRODUCT = "assets/usdrouteb/cartpole/meshes/b28e0f703779917b.glb.azmodel"
EVIDENCE = Path(
    os.environ.get(
        "ISAACLAB_R04_EVIDENCE",
        r"C:\Users\cloud.jin\Workspace\tmp\r04_headless_probe_20261126",
    )
)

VIEW_ID = 1
# Distinct from the 1920x1080 window swapchain; same official Cartpole FOV as R02.
OFFSCREEN_WIDTH = 320
OFFSCREEN_HEIGHT = 320
FOCAL_LENGTH_MM = 24.0
HORIZONTAL_APERTURE_MM = 20.955
NEAR_Z = 0.1
FAR_Z = 20.0
CAMERA_POS = [-5.0, 0.0, 2.0]
CAMERA_QUAT_W_WORLD = [0.0, 0.0, 0.0, 1.0]
STARTUP_TICKS = 60
SCENE_TICK_BUDGET = 90
RTT_COMPILE_TICK_BUDGET = 90
READBACK_TICK_BUDGET = 120
AOV_COLOR = 1
AOV_DEPTH = 2
# One attempt per mode. Generous because Host startup is slow; no retry.
SUBPROCESS_TIMEOUT_SEC = 900

CART_ID = 1
POLE_ID = 2
SLIDER_ID = 3
VISUALS = {
    "cart": {"position": [0.0, 0.0, 0.0], "scale": [0.2, 0.25, 0.2]},
    "pole": {"position": [0.0, 0.0, 0.47], "scale": [0.04, 0.06, 1.0]},
    "slider": {"position": [0.0, 0.0, 0.0], "scale": [0.03, 8.0, 0.06]},
}

SW_MINIMIZE = 6
SW_RESTORE = 9
SW_SHOW = 5


def _log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + message
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def _fx_fy() -> tuple[float, float]:
    fx = OFFSCREEN_WIDTH * FOCAL_LENGTH_MM / HORIZONTAL_APERTURE_MM
    fy = OFFSCREEN_HEIGHT * FOCAL_LENGTH_MM / HORIZONTAL_APERTURE_MM
    return float(fx), float(fy)


def _f32(values: list[float]):
    import array

    return array.array("f", [float(v) for v in values])


def _i64(values: list[int]):
    import array

    return array.array("q", [int(v) for v in values])


def _write_png_rgb(path: Path, width: int, height: int, rgb: bytes) -> None:
    if len(rgb) != width * height * 3:
        raise RuntimeError(f"RGB buffer length {len(rgb)} != {width}x{height}x3")

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + rgb[y * width * 3 : (y + 1) * width * 3] for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def _rgba_to_rgb(data: bytes, width: int, height: int) -> bytes:
    expected = width * height * 4
    if len(data) < expected:
        raise RuntimeError(f"RGBA buffer length {len(data)} < {expected}")
    out = bytearray(width * height * 3)
    for i in range(width * height):
        out[3 * i : 3 * i + 3] = data[4 * i : 4 * i + 3]
    return bytes(out)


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
        "pipeline_id": slot.get("pipeline_id"),
        "pass_path": slot.get("pass_path"),
        "pass_hierarchy": slot.get("pass_hierarchy"),
        "slot": slot.get("slot") or slot.get("slot_name"),
        "att_path": att.get("path") or slot.get("att_path") or slot.get("attachment_path"),
        "att_name": att.get("name"),
        "width": image.get("width"),
        "height": image.get("height"),
        "format": image.get("format"),
        "sample_count": image.get("sample_count"),
        "size_source_kind": att.get("size_source_kind") or slot.get("size_source_kind"),
        "pipeline_window_handle": slot.get("pipeline_window_handle"),
        "is_render_to_texture": slot.get("is_render_to_texture"),
        "is_swapchain_root": slot.get("is_swapchain_root"),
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
        expected = int(width) * int(height) * 4
        usable = raw[:expected]
        count = len(usable) // 4
        chans: list[list[int]] = [[], [], [], []]
        unique_rgb: set[tuple[int, int, int]] = set()
        nonzero = 0
        for i in range(count):
            r, g, b, a = usable[4 * i : 4 * i + 4]
            chans[0].append(r)
            chans[1].append(g)
            chans[2].append(b)
            chans[3].append(a)
            unique_rgb.add((r, g, b))
            if r or g or b:
                nonzero += 1
        if count:
            stats["channel_means"] = [sum(c) / len(c) for c in chans]
            stats["channel_mins"] = [min(c) for c in chans]
            stats["channel_maxs"] = [max(c) for c in chans]
            stats["nonzero_pixels"] = nonzero
            stats["unique_rgb"] = len(unique_rgb)
            stats["all_black"] = nonzero == 0
    elif format_name == "R32_FLOAT" and len(raw) >= 4:
        n = len(raw) // 4
        depth = struct.unpack("<" + "f" * n, raw[: n * 4])
        nan_count = sum(1 for v in depth if v != v)
        inf_count = sum(1 for v in depth if v in (float("inf"), float("-inf")))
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


def _pixel_diff(a: bytes, b: bytes, width: int, height: int, format_name: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "comparable": False,
        "len_a": len(a or b""),
        "len_b": len(b or b""),
        "format": format_name,
    }
    if not a or not b or len(a) != len(b):
        result["reason"] = "buffer length mismatch or empty"
        return result
    result["comparable"] = True
    if format_name == "R32_FLOAT":
        n = len(a) // 4
        fa = struct.unpack("<" + "f" * n, a[: n * 4])
        fb = struct.unpack("<" + "f" * n, b[: n * 4])
        abs_diff = [abs(x - y) for x, y in zip(fa, fb) if x == x and y == y]
        result["count"] = n
        result["finite_pairs"] = len(abs_diff)
        result["max_abs"] = max(abs_diff) if abs_diff else None
        result["mean_abs"] = (sum(abs_diff) / len(abs_diff)) if abs_diff else None
        result["differing"] = sum(1 for d in abs_diff if d > 0.0)
        result["differing_gt_1e-4"] = sum(1 for d in abs_diff if d > 1.0e-4)
        result["differing_gt_1e-3"] = sum(1 for d in abs_diff if d > 1.0e-3)
        return result
    expected = int(width) * int(height) * 4
    usable_a = a[:expected]
    usable_b = b[:expected]
    count = min(len(usable_a), len(usable_b)) // 4
    max_abs = 0
    total = 0.0
    differing = 0
    for i in range(count):
        pa = usable_a[4 * i : 4 * i + 4]
        pb = usable_b[4 * i : 4 * i + 4]
        pixel_max = 0
        for c in range(4):
            d = abs(pa[c] - pb[c])
            total += d
            if d > pixel_max:
                pixel_max = d
        if pixel_max > max_abs:
            max_abs = pixel_max
        if pixel_max > 0:
            differing += 1
    result["count"] = count
    result["max_abs"] = max_abs
    result["mean_abs"] = (total / (count * 4)) if count else None
    result["differing_pixels"] = differing
    result["differing_ratio"] = (differing / count) if count else None
    return result


def _json_ready(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{type(value).__name__} len={len(value)}>"
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    return value


def _user32():
    import ctypes

    return ctypes.windll.user32


def _force_foreground(hwnd: int) -> bool:
    """Best-effort focus change in the same process, including AttachThreadInput."""
    import ctypes
    from ctypes import wintypes

    user32 = _user32()
    kernel32 = ctypes.windll.kernel32
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    user32.AttachThreadInput.restype = wintypes.BOOL
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL
    user32.GetForegroundWindow.restype = wintypes.HWND
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD

    user32.ShowWindow(hwnd, SW_SHOW)
    user32.ShowWindow(hwnd, SW_RESTORE)
    current = int(user32.GetForegroundWindow() or 0)
    attached = False
    if current and current != hwnd:
        dummy = wintypes.DWORD(0)
        fg_tid = int(user32.GetWindowThreadProcessId(current, ctypes.byref(dummy)))
        our_tid = int(kernel32.GetCurrentThreadId())
        if fg_tid and our_tid and fg_tid != our_tid:
            attached = bool(user32.AttachThreadInput(fg_tid, our_tid, True))
        try:
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
            user32.SetActiveWindow(hwnd)
        finally:
            if attached:
                user32.AttachThreadInput(fg_tid, our_tid, False)
    else:
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
        user32.SetActiveWindow(hwnd)
    return int(user32.GetForegroundWindow() or 0) == int(hwnd)


def _window_state(hwnd: int) -> dict[str, Any]:
    import ctypes
    from ctypes import wintypes

    user32 = _user32()
    fg = int(user32.GetForegroundWindow() or 0)
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect)) if hwnd else None
    visible = bool(user32.IsWindowVisible(hwnd)) if hwnd else False
    iconic = bool(user32.IsIconic(hwnd)) if hwnd else False
    return {
        "hwnd": hwnd,
        "hwnd_hex": hex(hwnd) if hwnd else "0x0",
        "IsWindow": bool(user32.IsWindow(hwnd)) if hwnd else False,
        "IsWindowVisible": visible,
        "IsIconic": iconic,
        "IsZoomed": bool(user32.IsZoomed(hwnd)) if hwnd else False,
        "GetForegroundWindow": fg,
        "GetForegroundWindow_hex": hex(fg) if fg else "0x0",
        "foreground_is_self": bool(hwnd) and fg == hwnd,
        "unfocused_not_minimized": bool(hwnd) and (not iconic) and fg != hwnd,
        "rect": {"left": rect.left, "top": rect.top, "right": rect.right, "bottom": rect.bottom} if hwnd else None,
    }


def _enum_process_windows() -> list[dict[str, Any]]:
    import ctypes
    from ctypes import wintypes

    user32 = _user32()
    pid = os.getpid()
    console = int(kernel32_get_console_window() or 0)
    found: list[dict[str, Any]] = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def callback(hwnd, _lparam):
        proc = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(proc))
        if int(proc.value) != pid:
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        cls = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cls, 256)
        found.append(
            {
                **_window_state(int(hwnd)),
                "title": buf.value,
                "class": cls.value,
                "is_console": int(hwnd) == console,
            }
        )
        return True

    user32.EnumWindows(callback, 0)
    return found


def kernel32_get_console_window() -> int:
    import ctypes

    try:
        return int(ctypes.windll.kernel32.GetConsoleWindow() or 0)
    except Exception:  # noqa: BLE001
        return 0


class _FocusThief:
    def __init__(self) -> None:
        self.hwnd = 0
        self._atom = 0
        self._wndproc = None
        self._class_name = f"R04FocusThief_{os.getpid()}"

    def create(self) -> int:
        import ctypes
        from ctypes import wintypes

        user32 = _user32()
        LRESULT = ctypes.c_ssize_t
        WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, ctypes.c_uint, wintypes.WPARAM, wintypes.LPARAM)

        def _proc(hwnd, msg, wparam, lparam):
            if msg == 0x0010:  # WM_CLOSE
                user32.DestroyWindow(hwnd)
                return 0
            return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

        self._wndproc = WNDPROC(_proc)

        class WNDCLASS(ctypes.Structure):
            _fields_ = [
                ("style", ctypes.c_uint),
                ("lpfnWndProc", WNDPROC),
                ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int),
                ("hInstance", wintypes.HINSTANCE),
                ("hIcon", ctypes.c_void_p),
                ("hCursor", ctypes.c_void_p),
                ("hbrBackground", ctypes.c_void_p),
                ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR),
            ]

        wc = WNDCLASS()
        wc.style = 0
        wc.lpfnWndProc = self._wndproc
        wc.cbClsExtra = 0
        wc.cbWndExtra = 0
        kernel32 = ctypes.windll.kernel32
        kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        kernel32.GetModuleHandleW.restype = wintypes.HINSTANCE
        user32.RegisterClassW.restype = wintypes.ATOM
        user32.CreateWindowExW.argtypes = [
            wintypes.DWORD,
            wintypes.LPCWSTR,
            wintypes.LPCWSTR,
            wintypes.DWORD,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.HWND,
            wintypes.HMENU,
            wintypes.HINSTANCE,
            wintypes.LPVOID,
        ]
        user32.CreateWindowExW.restype = wintypes.HWND
        wc.hInstance = kernel32.GetModuleHandleW(None)
        wc.hIcon = None
        wc.hCursor = None
        wc.hbrBackground = 5  # COLOR_WINDOW
        wc.lpszMenuName = None
        wc.lpszClassName = self._class_name
        self._atom = int(user32.RegisterClassW(ctypes.byref(wc)) or 0)
        WS_OVERLAPPEDWINDOW = 0x00CF0000
        WS_VISIBLE = 0x10000000
        created = user32.CreateWindowExW(
            0,
            self._class_name,
            "R04 focus thief (unfocused-not-minimized)",
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            80,
            80,
            480,
            240,
            None,
            None,
            wc.hInstance,
            None,
        )
        self.hwnd = int(created or 0)
        if not self.hwnd:
            raise RuntimeError("failed to create focus-thief window")
        user32.ShowWindow(self.hwnd, SW_SHOW)
        user32.UpdateWindow(self.hwnd)
        return self.hwnd

    def steal_focus(self) -> bool:
        return _force_foreground(self.hwnd)

    def destroy(self) -> None:
        import ctypes

        user32 = _user32()
        if self.hwnd:
            user32.DestroyWindow(self.hwnd)
            self.hwnd = 0
        if self._atom:
            user32.UnregisterClassW(self._class_name, ctypes.windll.kernel32.GetModuleHandleW(None))
            self._atom = 0


def _cartpole_descriptor() -> str:
    if not MAPPING_JSON.is_file():
        raise RuntimeError(f"Cartpole mapping is missing: {MAPPING_JSON}")
    mapping = json.loads(MAPPING_JSON.read_text(encoding="utf-8"))
    if mapping.get("scene_id") != "cartpole":
        raise RuntimeError(f"unexpected mapping scene_id: {mapping.get('scene_id')}")
    objects = []
    for name, ident in (("cart", CART_ID), ("pole", POLE_ID), ("slider", SLIDER_ID)):
        objects.append(
            {
                "id": ident,
                "path": f"/cartpole/{name}",
                "visuals": [
                    {
                        "product": CARTPOLE_PRODUCT,
                        "position": VISUALS[name]["position"],
                        "quaternion": [0.0, 0.0, 0.0, 1.0],
                        "scale": VISUALS[name]["scale"],
                    }
                ],
            }
        )
    return json.dumps({"objects": objects})


def _apply_link_poses(native: Any, links: dict[str, list[float]], frame_id: int) -> None:
    ids = memoryview(_i64([CART_ID, POLE_ID, SLIDER_ID]).tobytes()).cast("q", (3,))
    positions = memoryview(_f32([*links["cart"], *links["pole"], *links["slider"]]).tobytes()).cast("f", (3, 3))
    quats = memoryview(_f32([0.0, 0.0, 0.0, 1.0] * 3).tobytes()).cast("f", (3, 4))
    native.update_transforms(frame_id=frame_id, ids=ids, positions=positions, quaternions=quats)
    for _ in range(8):
        native.tick()


def _wait_for_rtt_compiled(native: Any, log_path: Path) -> dict[str, Any]:
    last_error = "offscreen RTT attachments were not compiled at the declared size"
    last_tree: dict[str, Any] | None = None
    for _ in range(RTT_COMPILE_TICK_BUDGET):
        native.tick()
        tree = json.loads(native.dump_live_pass_tree())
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
            ids = [p.get("id") for p in rtt]
            _log(
                log_path,
                "offscreen RTT compiled "
                f"color={color_desc.get('width')}x{color_desc.get('height')} {color_desc.get('format')} "
                f"depth={depth_desc.get('width')}x{depth_desc.get('height')} {depth_desc.get('format')} "
                f"pipeline_ids={ids} (dynamic, not hard-coded) "
                f"pipeline_window_handle={color_desc.get('pipeline_window_handle')} "
                f"tick_count={native.tick_count()}",
            )
            return {"tree": tree, "color": color_desc, "depth": depth_desc, "rtt_pipelines": rtt}
        last_error = (
            f"RTT not yet at declared size: color={color_desc.get('width')}x{color_desc.get('height')} "
            f"depth={depth_desc.get('width')}x{depth_desc.get('height')}"
        )
    if last_tree is not None:
        (EVIDENCE / "last_failed_pass_tree.json").write_text(json.dumps(last_tree, indent=2), encoding="utf-8")
    raise RuntimeError(last_error)


def _capture_aov(native: Any, aov: int, log_path: Path, label: str, session: int) -> dict[str, Any]:
    pin = {"session": session, "frame_id": int(native.tick_count())}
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
    if info.get("buffer") is not None:
        raise RuntimeError("poll_offscreen_readback returned a buffer; pixels must come from copy")
    copied = native.copy_offscreen_readback(capture_id)
    data = bytes(copied.get("data") or b"")
    if not data:
        raise RuntimeError(f"{label} copy_offscreen_readback returned no bytes")
    stats = _buffer_stats(data, int(info["width"]), int(info["height"]), str(info["format"]))
    _log(log_path, f"{label} stats {json.dumps(stats)}")
    record = {k: v for k, v in info.items() if k != "buffer"}
    record["data"] = data
    record["wait_ticks"] = ticks
    record["stats"] = stats
    record["used_request_frame_capture"] = False
    record["used_env_step"] = False
    return record


def _capture_pair(native: Any, log_path: Path, label: str, session: int) -> dict[str, Any]:
    color = _capture_aov(native, AOV_COLOR, log_path, f"{label}_color", session)
    depth = _capture_aov(native, AOV_DEPTH, log_path, f"{label}_depth", session + 1)
    return {"color": color, "depth": depth}


def _summarize_capture(capture: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("color", "depth"):
        item = capture.get(name) or {}
        out[name] = {
            "readback_state": item.get("readback_state"),
            "width": item.get("width"),
            "height": item.get("height"),
            "format": item.get("format"),
            "sample_count": item.get("sample_count"),
            "byte_count": item.get("byte_count") or (len(item["data"]) if item.get("data") else None),
            "slot_name": item.get("slot_name"),
            "pass_hierarchy": item.get("pass_hierarchy"),
            "attachment_path": item.get("attachment_path"),
            "stats": item.get("stats"),
            "wait_ticks": item.get("wait_ticks"),
        }
    return out


def _compare_pair(baseline: dict[str, Any], other: dict[str, Any], label: str) -> dict[str, Any]:
    result: dict[str, Any] = {"label": label, "aovs": {}}
    for name in ("color", "depth"):
        left = baseline.get(name) or {}
        right = other.get(name) or {}
        fmt = str(left.get("format") or right.get("format") or "")
        width = int(left.get("width") or OFFSCREEN_WIDTH)
        height = int(left.get("height") or OFFSCREEN_HEIGHT)
        diff = _pixel_diff(left.get("data") or b"", right.get("data") or b"", width, height, fmt)
        result["aovs"][name] = {
            "descriptor_match": (
                left.get("width") == right.get("width")
                and left.get("height") == right.get("height")
                and left.get("format") == right.get("format")
                and left.get("readback_state") == "Success"
                and right.get("readback_state") == "Success"
            ),
            "baseline_state": left.get("readback_state"),
            "other_state": right.get("readback_state"),
            "baseline_all_zero": bool((left.get("stats") or {}).get("all_zero")),
            "other_all_zero": bool((right.get("stats") or {}).get("all_zero")),
            "other_all_black": bool((right.get("stats") or {}).get("all_black")),
            "pixel_diff": diff,
        }
    return result


def _save_color_png(evidence: Path, name: str, capture: dict[str, Any]) -> str | None:
    color = capture.get("color") or {}
    data = color.get("data")
    if not data:
        return None
    path = evidence / name
    rgb = _rgba_to_rgb(data, int(color["width"]), int(color["height"]))
    _write_png_rgb(path, int(color["width"]), int(color["height"]), rgb)
    return str(path)


def _save_depth(evidence: Path, name: str, capture: dict[str, Any]) -> str | None:
    depth = capture.get("depth") or {}
    data = depth.get("data")
    if not data:
        return None
    path = evidence / name
    path.write_bytes(data)
    return str(path)


def _boot_host(log_path: Path, evidence: Path, *, create_window: bool, headless_probe: bool) -> Any:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from isaaclab_o3de.native import (  # pylint: disable=import-outside-toplevel
        HOST_OUTPUT,
        PROFILE_BIN,
        ensure_curated_deps,
        load_native,
    )

    ensure_curated_deps()
    native = load_native()
    required = [
        "create",
        "create_offscreen_view",
        "destroy_offscreen_view",
        "set_offscreen_camera_pose",
        "set_offscreen_camera_projection",
        "submit_offscreen_readback",
        "poll_offscreen_readback",
        "copy_offscreen_readback",
        "dump_live_pass_tree",
        "load_mapped_scene",
        "update_transforms",
        "window_handle",
        "can_capture",
        "is_null_rhi",
        "capture_diagnostics",
    ]
    missing = [name for name in required if not hasattr(native, name)]
    if missing:
        raise RuntimeError(f"native module is missing {missing}; rebuild IsaacLabBridge.NativeHost")
    if native.is_open():
        raise RuntimeError("host already open in this process; R04 modes must run in a fresh subprocess")
    _log(
        log_path,
        f"creating exclusive host create_window={create_window} headless_probe={headless_probe} "
        f"pyd={HOST_OUTPUT / 'isaaclab_o3de_native.pyd'} profile={PROFILE_BIN}",
    )
    native.create(
        engine_path=str(ENGINE),
        project_path=str(PROJECT),
        profile_bin_path=str(PROFILE_BIN),
        project_build_path="build/windows",
        log_path=str(evidence / "o3de_logs"),
        create_window=create_window,
        headless_probe=headless_probe,
    )
    if not native.is_open():
        raise RuntimeError("host did not open")
    if native.pid() != os.getpid():
        raise RuntimeError(f"host pid {native.pid()} != python pid {os.getpid()}")
    if not native.level_requested():
        raise RuntimeError("LoadLevel isaaclabempty was not requested")
    for _ in range(STARTUP_TICKS):
        native.tick()
    _log(
        log_path,
        f"startup tick_count={native.tick_count()} scene_ready={native.scene_ready()} "
        f"diagnostics={json.dumps(_json_ready(native.capture_diagnostics()))}",
    )
    return native


def _setup_cartpole_and_rtt(native: Any, log_path: Path, evidence: Path, tree_name: str) -> dict[str, Any]:
    generation = native.load_mapped_scene(_cartpole_descriptor())
    _log(log_path, f"load_mapped_scene generation={generation} objects=cart,pole,slider product={CARTPOLE_PRODUCT}")
    _apply_link_poses(native, {"cart": [0.0, 0.0, 0.0], "pole": [0.0, 0.0, 0.0], "slider": [0.0, 0.0, 0.0]}, frame_id=1)
    for _ in range(SCENE_TICK_BUDGET):
        native.tick()
    native.create_offscreen_view(VIEW_ID, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
    compiled = _wait_for_rtt_compiled(native, log_path)
    (evidence / tree_name).write_text(json.dumps(compiled["tree"], indent=2), encoding="utf-8")
    if compiled["color"]["width"] == 1920 or compiled["color"]["height"] == 1080:
        raise RuntimeError("offscreen color size still matches the window swapchain 1920x1080")
    pose_info = native.set_offscreen_camera_pose(VIEW_ID, _f32(CAMERA_POS), _f32(CAMERA_QUAT_W_WORLD))
    fx, fy = _fx_fy()
    proj_info = native.set_offscreen_camera_projection(
        VIEW_ID, fx, fy, 0.5 * OFFSCREEN_WIDTH, 0.5 * OFFSCREEN_HEIGHT, NEAR_Z, FAR_Z, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT
    )
    _log(log_path, "applied pose " + json.dumps(_json_ready({k: v for k, v in pose_info.items() if "4x4" not in k})))
    _log(log_path, "applied projection " + json.dumps(_json_ready({k: v for k, v in proj_info.items() if "4x4" not in k})))
    for _ in range(8):
        native.tick()
    compiled["pose"] = pose_info
    compiled["projection"] = {k: v for k, v in proj_info.items() if "4x4" not in k}
    return compiled


def run_a19(evidence: Path = EVIDENCE) -> dict[str, Any]:
    evidence.mkdir(parents=True, exist_ok=True)
    log_path = evidence / "r04_a19.log"
    result: dict[str, Any] = {
        "mode": "a19",
        "pid": os.getpid(),
        "ok": False,
        "used_request_frame_capture": False,
        "used_env_step": False,
        "used_second_host": False,
        "offscreen_size": [OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT],
    }
    native = None
    thief: _FocusThief | None = None
    hwnd = 0
    try:
        _log(log_path, "R04 A.19 focus/minimize probe start")
        native = _boot_host(log_path, evidence, create_window=True, headless_probe=False)
        compiled = _setup_cartpole_and_rtt(native, log_path, evidence, "live_pass_tree_a19.json")
        result["diagnostics"] = native.capture_diagnostics()
        result["can_capture"] = bool(native.can_capture())
        result["is_null_rhi"] = bool(native.is_null_rhi())
        result["rtt"] = {
            "color": compiled["color"],
            "depth": compiled["depth"],
            "pipeline_ids": [p.get("id") for p in compiled["rtt_pipelines"]],
        }
        hwnd = int(native.window_handle() or 0)
        if hwnd == 0:
            raise RuntimeError("A.19 windowed baseline unexpectedly has a null HWND")

        user32 = _user32()
        user32.ShowWindow(hwnd, SW_RESTORE)
        focused = _force_foreground(hwnd)
        for _ in range(4):
            native.tick()
        # Re-assert after tick() message pump, which can change activation.
        focused = _force_foreground(hwnd) or focused
        fg_state = _window_state(hwnd)
        fg_state["force_foreground"] = focused
        _log(log_path, "foreground window state " + json.dumps(fg_state))
        if not fg_state["foreground_is_self"] or fg_state["IsIconic"]:
            raise RuntimeError(
                "failed to place the host in the foreground for the A.19 baseline; "
                f"state={fg_state}"
            )
        foreground = _capture_pair(native, log_path, "foreground", session=100)
        _save_color_png(evidence, "a19_foreground.png", foreground)
        _save_depth(evidence, "a19_foreground_depth.r32", foreground)
        if foreground["color"].get("data"):
            (evidence / "a19_foreground_color.rgba").write_bytes(foreground["color"]["data"])
        if (foreground["color"]["stats"] or {}).get("all_zero") or (foreground["color"]["stats"] or {}).get("all_black"):
            raise RuntimeError(f"foreground color is all zero/black: {foreground['color']['stats']}")

        thief = _FocusThief()
        thief_hwnd = thief.create()
        stolen = thief.steal_focus()
        for _ in range(6):
            native.tick()
        unfocused_state = _window_state(hwnd)
        unfocused_state["thief_hwnd"] = thief_hwnd
        unfocused_state["thief_is_foreground"] = int(user32.GetForegroundWindow() or 0) == int(thief_hwnd)
        unfocused_state["steal_returned"] = stolen
        _log(log_path, "unfocused-not-minimized window state " + json.dumps(unfocused_state))
        if unfocused_state["IsIconic"]:
            raise RuntimeError("unfocused probe unexpectedly minimized the host (IsIconic=true)")
        if unfocused_state["foreground_is_self"]:
            raise RuntimeError(
                "failed to move focus off the host window; GetForegroundWindow still equals host HWND"
            )
        if unfocused_state["IsWindowVisible"] is False:
            _log(log_path, "warning: host IsWindowVisible became false during unfocus; recording as-is")
        unfocused = _capture_pair(native, log_path, "unfocused_not_minimized", session=110)
        _save_color_png(evidence, "a19_unfocused_not_minimized.png", unfocused)
        _save_depth(evidence, "a19_unfocused_not_minimized_depth.r32", unfocused)

        user32.ShowWindow(hwnd, SW_MINIMIZE)
        for _ in range(6):
            native.tick()
        minimized_state = _window_state(hwnd)
        _log(log_path, "minimized window state " + json.dumps(minimized_state))
        if not minimized_state["IsIconic"]:
            raise RuntimeError("ShowWindow(SW_MINIMIZE) did not set IsIconic=true")
        minimized = _capture_pair(native, log_path, "minimized", session=120)
        _save_color_png(evidence, "a19_minimized.png", minimized)
        _save_depth(evidence, "a19_minimized_depth.r32", minimized)

        user32.ShowWindow(hwnd, SW_RESTORE)
        user32.SetForegroundWindow(hwnd)
        for _ in range(4):
            native.tick()

        cmp_unfocused = _compare_pair(foreground, unfocused, "foreground_vs_unfocused_not_minimized")
        cmp_minimized = _compare_pair(foreground, minimized, "foreground_vs_minimized")
        result["window_states"] = {
            "foreground": fg_state,
            "unfocused_not_minimized": unfocused_state,
            "minimized": minimized_state,
        }
        result["captures"] = {
            "foreground": _summarize_capture(foreground),
            "unfocused_not_minimized": _summarize_capture(unfocused),
            "minimized": _summarize_capture(minimized),
        }
        result["comparisons"] = {"unfocused_not_minimized": cmp_unfocused, "minimized": cmp_minimized}
        result["conclusion"] = {
            "unfocused_not_minimized_success": all(
                cmp_unfocused["aovs"][n]["other_state"] == "Success" for n in ("color", "depth")
            ),
            "minimized_success": all(cmp_minimized["aovs"][n]["other_state"] == "Success" for n in ("color", "depth")),
            "unfocused_not_minimized_black": bool(cmp_unfocused["aovs"]["color"]["other_all_black"]),
            "minimized_black": bool(cmp_minimized["aovs"]["color"]["other_all_black"]),
            "depends_on_swapchain_present": bool(
                cmp_unfocused["aovs"]["color"]["other_all_black"] or cmp_minimized["aovs"]["color"]["other_all_black"]
                or cmp_unfocused["aovs"]["color"]["other_all_zero"] or cmp_minimized["aovs"]["color"]["other_all_zero"]
            ),
        }
        result["ok"] = True
        _log(log_path, "A.19 conclusion " + json.dumps(result["conclusion"]))
        return result
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        _log(log_path, "A.19 stopped without retry: " + result["error"])
        _log(log_path, result["traceback"])
        try:
            if hwnd:
                _user32().ShowWindow(hwnd, SW_RESTORE)
        except Exception:  # noqa: BLE001
            pass
        return result
    finally:
        if thief is not None:
            try:
                thief.destroy()
            except Exception:  # noqa: BLE001
                pass
        # Do not Close()+Create() later in this process. Leave shutdown to process exit.
        (evidence / "r04_a19_result.json").write_text(json.dumps(_json_ready(result), indent=2), encoding="utf-8")


def _l4_verdict(diagnostics: dict[str, Any], windows: list[dict[str, Any]], compiled: dict[str, Any], capture: dict[str, Any]) -> dict[str, Any]:
    hwnd = int((diagnostics or {}).get("window_handle") or 0)
    game_windows = [
        w
        for w in windows
        if not w.get("is_console") and w.get("IsWindow") and (w.get("IsWindowVisible") or w.get("hwnd") == hwnd)
    ]
    visible_non_console = [w for w in windows if not w.get("is_console") and w.get("IsWindowVisible")]
    swapchain = (compiled.get("tree") or {}).get("swapchain")
    color = compiled.get("color") or {}
    no_default_hwnd = hwnd == 0
    no_visible_game_window = len(visible_non_console) == 0
    # Hidden HWND (created then SW_HIDE) still fails L4.
    hidden_hwnd_present = hwnd != 0
    size_not_from_swapchain = True
    size_notes = []
    if isinstance(swapchain, dict):
        if color.get("width") == swapchain.get("width") and color.get("height") == swapchain.get("height"):
            size_not_from_swapchain = False
            size_notes.append("offscreen size matches a recorded swapchain")
    if color.get("width") == 1920 and color.get("height") == 1080:
        size_not_from_swapchain = False
        size_notes.append("offscreen size is 1920x1080")
    if color.get("pipeline_window_handle") not in (0, None):
        size_not_from_swapchain = False
        size_notes.append(f"RTT pipeline_window_handle={color.get('pipeline_window_handle')}")
    if str(color.get("size_source_kind") or "").startswith("window_swapchain"):
        size_not_from_swapchain = False
        size_notes.append(f"size_source_kind={color.get('size_source_kind')}")
    readback_ok = (
        (capture.get("color") or {}).get("readback_state") == "Success"
        and (capture.get("depth") or {}).get("readback_state") == "Success"
        and not (capture.get("color") or {}).get("stats", {}).get("all_zero")
        and not (capture.get("color") or {}).get("stats", {}).get("all_black")
    )
    can_capture = bool((diagnostics or {}).get("can_capture"))
    is_null = bool((diagnostics or {}).get("is_null_rhi"))
    rhi = str((diagnostics or {}).get("rhi_name") or "")
    real_dx12 = (not is_null) and ("dx12" in rhi.lower() or rhi.lower() == "dx12")
    # If RHI name is empty but not NullRHI, still record as not-null.
    if not is_null and not rhi:
        real_dx12 = True
        size_notes.append("rhi_name empty but is_null_rhi=false")

    l4_1 = bool(no_default_hwnd and no_visible_game_window and not hidden_hwnd_present)
    l4_2 = bool(size_not_from_swapchain)
    l4_3 = bool(readback_ok)
    if hidden_hwnd_present:
        verdict = "infeasible"
        reason = (
            "A default HWND exists (possibly hidden). L4 forbids treating a hidden "
            "or minimized NativeWindow as true headless."
        )
    elif is_null:
        verdict = "infeasible"
        reason = "RHI is NullRHI; this is not a real DX12 windowless path."
    elif l4_1 and l4_2 and l4_3 and real_dx12:
        verdict = "feasible"
        reason = "Windowless DX12 console-mode satisfied all three L4 conditions."
    elif not l4_1 and not hidden_hwnd_present and (l4_2 or l4_3):
        verdict = "not_fully_verified"
        reason = "No default HWND was reported, but extra visible non-console windows or incomplete L4 evidence remain."
    else:
        verdict = "infeasible"
        reason = "One or more L4 conditions failed, or CapturePassAttachmentWithCallback did not return a usable buffer."

    return {
        "verdict": verdict,
        "reason": reason,
        "l4": {
            "no_visible_window_and_no_default_hwnd": l4_1,
            "offscreen_size_not_from_swapchain": l4_2,
            "readback_success_consistent_or_documented": l4_3,
        },
        "can_capture_alone_insufficient": True,
        "can_capture": can_capture,
        "is_null_rhi": is_null,
        "rhi_name": rhi,
        "window_handle": hwnd,
        "hidden_hwnd_present": hidden_hwnd_present,
        "visible_non_console_windows": visible_non_console,
        "game_windows": game_windows,
        "size_notes": size_notes,
        "create_window_requested": (diagnostics or {}).get("create_window_requested"),
        "app_is_headless": (diagnostics or {}).get("app_is_headless"),
        "app_is_console_mode": (diagnostics or {}).get("app_is_console_mode"),
        "default_viewport_available": (diagnostics or {}).get("default_viewport_available"),
    }


def run_a6(evidence: Path = EVIDENCE) -> dict[str, Any]:
    evidence.mkdir(parents=True, exist_ok=True)
    log_path = evidence / "r04_a6.log"
    result: dict[str, Any] = {
        "mode": "a6",
        "pid": os.getpid(),
        "ok": False,
        "used_request_frame_capture": False,
        "used_env_step": False,
        "used_second_host": False,
        "offscreen_size": [OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT],
        "verdict": "infeasible",
    }
    native = None
    try:
        _log(log_path, "R04 A.6 true-headless (no HWND, DX12 console-mode) probe start")
        native = _boot_host(log_path, evidence, create_window=False, headless_probe=True)
        diagnostics = native.capture_diagnostics()
        windows = _enum_process_windows()
        result["diagnostics"] = diagnostics
        result["process_windows"] = windows
        _log(log_path, "diagnostics " + json.dumps(_json_ready(diagnostics)))
        _log(log_path, "process windows " + json.dumps(_json_ready(windows)))
        compiled = _setup_cartpole_and_rtt(native, log_path, evidence, "live_pass_tree_a6.json")
        result["rtt"] = {
            "color": compiled["color"],
            "depth": compiled["depth"],
            "pipeline_ids": [p.get("id") for p in compiled["rtt_pipelines"]],
            "tree_swapchain": (compiled["tree"] or {}).get("swapchain"),
            "tree_hwnd": (compiled["tree"] or {}).get("hwnd"),
            "create_window_requested": (compiled["tree"] or {}).get("create_window_requested"),
            "default_viewport_available": (compiled["tree"] or {}).get("default_viewport_available"),
            "can_capture": (compiled["tree"] or {}).get("can_capture"),
            "is_null_rhi": (compiled["tree"] or {}).get("is_null_rhi"),
            "app_is_console_mode": (compiled["tree"] or {}).get("app_is_console_mode"),
            "app_is_headless": (compiled["tree"] or {}).get("app_is_headless"),
        }
        capture = _capture_pair(native, log_path, "headless", session=200)
        _save_color_png(evidence, "a6_headless.png", capture)
        _save_depth(evidence, "a6_headless_depth.r32", capture)
        if capture["color"].get("data"):
            (evidence / "a6_headless_color.rgba").write_bytes(capture["color"]["data"])
        result["captures"] = {"headless": _summarize_capture(capture)}

        baseline_rgba = evidence / "a19_foreground_color.rgba"
        baseline_depth = evidence / "a19_foreground_depth.r32"
        if (baseline_rgba.is_file() or baseline_depth.is_file()):
            result["comparison_vs_a19_foreground"] = _compare_pair(
                {
                    "color": {
                        "data": baseline_rgba.read_bytes() if baseline_rgba.is_file() else b"",
                        "width": OFFSCREEN_WIDTH,
                        "height": OFFSCREEN_HEIGHT,
                        "format": "R8G8B8A8_UNORM",
                        "readback_state": "Success",
                        "stats": {},
                    },
                    "depth": {
                        "data": baseline_depth.read_bytes() if baseline_depth.is_file() else b"",
                        "width": OFFSCREEN_WIDTH,
                        "height": OFFSCREEN_HEIGHT,
                        "format": "R32_FLOAT",
                        "readback_state": "Success",
                        "stats": {},
                    },
                },
                capture,
                "a19_foreground_vs_a6",
            )

        result["l4"] = _l4_verdict(diagnostics, windows, compiled, capture)
        result["verdict"] = result["l4"]["verdict"]
        result["ok"] = True
        _log(log_path, "A.6 L4 " + json.dumps(_json_ready(result["l4"])))
        return result
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        try:
            if native is not None and hasattr(native, "capture_diagnostics"):
                result["diagnostics"] = native.capture_diagnostics()
                result["process_windows"] = _enum_process_windows()
                result["l4"] = _l4_verdict(
                    result.get("diagnostics") or {},
                    result.get("process_windows") or [],
                    result.get("rtt") or {},
                    {},
                )
                result["verdict"] = "infeasible"
        except Exception as diag_exc:  # noqa: BLE001
            result["diagnostics_error"] = f"{type(diag_exc).__name__}: {diag_exc}"
            result["verdict"] = "infeasible"
        _log(log_path, "A.6 stopped without retry: " + result["error"])
        _log(log_path, result["traceback"])
        # Honest fail-closed conclusion is a successful probe outcome (exit 0 at orchestrator).
        result["ok"] = True
        result["fail_closed"] = True
        return result
    finally:
        (evidence / "r04_a6_result.json").write_text(json.dumps(_json_ready(result), indent=2), encoding="utf-8")


def _run_subprocess(mode: str, evidence: Path, log_path: Path) -> dict[str, Any]:
    env = os.environ.copy()
    env["ISAACLAB_R04_MODE"] = mode
    env["ISAACLAB_R04_EVIDENCE"] = str(evidence)
    cmd = [sys.executable, str(Path(__file__).resolve())]
    _log(log_path, f"launching {mode} subprocess: {cmd}")
    try:
        completed = subprocess.run(
            cmd,
            cwd=str(Path(__file__).resolve().parents[1]),
            env=env,
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT_SEC,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        _log(log_path, f"{mode} subprocess timed out after {SUBPROCESS_TIMEOUT_SEC}s; killed, no retry")
        return {
            "ok": False,
            "mode": mode,
            "error": f"TimeoutExpired: {exc}",
            "timed_out": True,
            "verdict": "infeasible" if mode == "a6" else None,
        }
    stdout_path = evidence / f"r04_{mode}_stdout.log"
    stderr_path = evidence / f"r04_{mode}_stderr.log"
    stdout_path.write_text(completed.stdout or "", encoding="utf-8")
    stderr_path.write_text(completed.stderr or "", encoding="utf-8")
    _log(log_path, f"{mode} subprocess exit={completed.returncode}")
    result_path = evidence / f"r04_{mode}_result.json"
    payload: dict[str, Any]
    if result_path.is_file():
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    else:
        payload = {"ok": False, "mode": mode, "error": "subprocess left no result json"}
    payload["returncode"] = completed.returncode
    payload["stdout_log"] = str(stdout_path)
    payload["stderr_log"] = str(stderr_path)
    if completed.returncode != 0 and mode == "a6":
        payload.setdefault("verdict", "infeasible")
        payload["crash_or_nonzero_exit"] = True
        payload["ok"] = True  # measured infeasibility is a valid R04 outcome
        payload["fail_closed"] = True
    return payload


def run_orchestrator(evidence: Path = EVIDENCE) -> dict[str, Any]:
    evidence.mkdir(parents=True, exist_ok=True)
    log_path = evidence / "r04.log"
    if log_path.exists():
        log_path.unlink()
    _log(log_path, "R04 orchestrator start (A.19 then A.6, separate processes, no retry)")
    a19 = _run_subprocess("a19", evidence, log_path)
    # Persist raw color bytes from A.19 if the child saved them via PNG only.
    # Child already writes a19_foreground.png / depth.r32. Color rgba is written below if present in result (it is not; pixels stay in child only).
    a6 = _run_subprocess("a6", evidence, log_path)

    l4 = a6.get("l4") or {
        "verdict": a6.get("verdict") or "infeasible",
        "reason": a6.get("error") or "A.6 subprocess did not produce L4 details",
        "l4": {
            "no_visible_window_and_no_default_hwnd": False,
            "offscreen_size_not_from_swapchain": False,
            "readback_success_consistent_or_documented": False,
        },
        "can_capture_alone_insufficient": True,
    }
    result = {
        "ok": bool(a19.get("ok") and a6.get("ok")),
        "used_request_frame_capture": False,
        "used_env_step": False,
        "a19": {
            "ok": a19.get("ok"),
            "error": a19.get("error"),
            "conclusion": a19.get("conclusion"),
            "comparisons": a19.get("comparisons"),
            "captures": a19.get("captures"),
            "window_states": a19.get("window_states"),
            "returncode": a19.get("returncode"),
        },
        "a6": {
            "ok": a6.get("ok"),
            "error": a6.get("error"),
            "verdict": a6.get("verdict"),
            "l4": l4,
            "diagnostics": a6.get("diagnostics"),
            "captures": a6.get("captures"),
            "comparison_vs_a19_foreground": a6.get("comparison_vs_a19_foreground"),
            "returncode": a6.get("returncode"),
            "crash_or_nonzero_exit": a6.get("crash_or_nonzero_exit"),
            "fail_closed": a6.get("fail_closed"),
        },
        "phase1_default_unchanged": "headless=False; create_window default remains True",
        "headless_true_fail_closed": (a6.get("verdict") != "feasible"),
    }
    (evidence / "r04_result.json").write_text(json.dumps(_json_ready(result), indent=2), encoding="utf-8")
    _log(log_path, "R04 orchestrator result " + json.dumps(_json_ready(result), indent=2))
    if not result["ok"]:
        raise RuntimeError(f"R04 probe did not complete cleanly: {json.dumps(_json_ready(result))[:2000]}")
    return result


def test_r04_headless_and_focus_probe():
    mode = os.environ.get("ISAACLAB_R04_MODE", "orchestrator").strip().lower()
    evidence = Path(os.environ.get("ISAACLAB_R04_EVIDENCE", str(EVIDENCE)))
    if mode == "a19":
        result = run_a19(evidence)
        if not result.get("ok"):
            raise RuntimeError(result.get("error") or "A.19 failed")
        return result
    if mode == "a6":
        result = run_a6(evidence)
        # Infeasible + documented fail-closed is a passing author-side outcome.
        if not result.get("ok"):
            raise RuntimeError(result.get("error") or "A.6 failed to record a verdict")
        return result
    return run_orchestrator(evidence)


if __name__ == "__main__":
    test_r04_headless_and_focus_probe()
