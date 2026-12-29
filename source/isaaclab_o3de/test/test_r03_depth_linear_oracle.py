"""R03 / PTC-30 author-side probe: DepthLinear units and clear/sky sentinel (A.1 / A.16 / L3).

Reads the offscreen RTT DepthLinear attachment (not raw depth / D32_FLOAT_S8X24_UINT)
through CapturePassAttachmentWithCallback -> C++ staging -> copy_offscreen_readback.
The test only calls tick(), never env.step, never request_frame_capture(), and never
takes a window screenshot. New tests live in source/isaaclab_o3de/test/ (C4).

Numerical oracle (L3): a known unit-cube visual (Cartpole mapping product, official
cart X half-thickness 0.1 m, plus a larger same-mesh plane for off-axis sampling)
is placed so its front face sits at known camera-forward distances. Measured
DepthLinear is compared with the exact image-plane distance z_expected, and with
the off-axis Euclidean (radial) alternative, under Cartpole clipping_range=(0.1, 20.0).
Clear/sky pixels are cross-checked at far=20, 50 and 1024. The A.1 formula is
frozen from these measurements. Missed pixels are never rewritten to 0.0.
"""

from __future__ import annotations

import array
import json
import math
import os
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Any


def _f32(values):
    return array.array("f", (float(v) for v in values))


def _i64(values):
    return array.array("q", (int(v) for v in values))


ENGINE = Path(r"C:\Users\cloud.jin\Workspace\o3de")
PROJECT = Path(r"C:\Users\cloud.jin\Workspace\IsaacLabO3DEProject-ptc17")
MAPPING_JSON = PROJECT / "mappings_v2.7" / "cartpole.json"
CARTPOLE_PRODUCT = "assets/usdrouteb/cartpole/meshes/b28e0f703779917b.glb.azmodel"
EVIDENCE = Path(
    os.environ.get(
        "ISAACLAB_R03_EVIDENCE",
        r"C:\Users\cloud.jin\Workspace\tmp\r03_depth_linear_oracle_20261126",
    )
)

VIEW_ID = 1
# Distinct from the 1920x1080 window swapchain; square pixels so fx == fy.
OFFSCREEN_WIDTH = 320
OFFSCREEN_HEIGHT = 320
# Official CartpoleTiledCameraCfg spawn: focal_length=24.0, horizontal_aperture=20.955,
# clipping_range=(0.1, 20.0).
FOCAL_LENGTH_MM = 24.0
HORIZONTAL_APERTURE_MM = 20.955
NEAR_Z = 0.1
FAR_Z = 20.0
FAR_CROSS = (20.0, 50.0, 1024.0)
ORACLE_DISTANCES = (2.0, 4.0, 5.0, 8.0)
OFFICIAL_CAMERA_POS = [-5.0, 0.0, 2.0]
ORACLE_CAMERA_POS = [0.0, 0.0, 0.0]
CAMERA_QUAT_W_WORLD = [0.0, 0.0, 0.0, 1.0]
# Park unused bodies well behind the camera for every pose used in this test.
PARK_POS = [-100.0, 0.0, 0.0]

STARTUP_TICKS = 60
SCENE_TICK_BUDGET = 90
RTT_COMPILE_TICK_BUDGET = 90
READBACK_TICK_BUDGET = 120
POSE_SETTLE_TICKS = 8

AOV_COLOR = 1
AOV_DEPTH = 2

CART_ID = 1
POLE_ID = 2
SLIDER_ID = 3
PLANE_ID = 4

# Mapping v2.7 cartpole.json: implicit unit cube [-0.5, 0.5]^3, local_to_link.
# Official cart scale X=0.2 => half-thickness along camera +X is 0.10 m.
CART_SCALE = [0.2, 0.25, 0.2]
CART_HALF_X = 0.5 * CART_SCALE[0]
# Same mesh and same X half-thickness; enlarged Y/Z so the front face covers
# the FOV at every oracle distance (needed for plane-vs-radial and for a
# stable center window).
PLANE_SCALE = [0.2, 8.0, 8.0]
PLANE_HALF_X = 0.5 * PLANE_SCALE[0]
POLE_VISUAL = {"position": [0.0, 0.0, 0.47], "scale": [0.04, 0.06, 1.0]}
SLIDER_VISUAL = {"position": [0.0, 0.0, 0.0], "scale": [0.03, 8.0, 0.06]}

# Hard numerical gates (L3). Raw DepthLinear is expected to already be meters
# of image-plane distance, so the tolerance is tight; failures are reported,
# never auto-retried.
ABS_ERR_MAX_M = 0.05
REL_ERR_MAX = 0.01
SENTINEL_ABS_ERR_MAX = 1e-3
CENTER_WINDOW = 11
# A mid-radius off-axis ring used to distinguish plane depth from radial depth.
OFFAXIS_PIXEL_RADIUS = 150

OBJECT_ORDER = ("cart", "pole", "slider", "plane")
OBJECT_IDS = (CART_ID, POLE_ID, SLIDER_ID, PLANE_ID)

RAW_DEPTH_FORMAT_MARKERS = (
    "D32_FLOAT_S8X24_UINT",
    "D24_UNORM_S8_UINT",
    "D16_UNORM",
    "D32_FLOAT",
)


def _log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + message
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def _fx_fy() -> tuple[float, float]:
    fx = OFFSCREEN_WIDTH * FOCAL_LENGTH_MM / HORIZONTAL_APERTURE_MM
    fy = OFFSCREEN_HEIGHT * FOCAL_LENGTH_MM / HORIZONTAL_APERTURE_MM
    return fx, fy


def _json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, float):
        if value != value:
            return "NaN"
        if value == float("inf"):
            return "+inf"
        if value == float("-inf"):
            return "-inf"
    return value


def _write_png_rgb(path: Path, width: int, height: int, rgb: bytes) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + rgb[y * width * 3 : (y + 1) * width * 3] for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def _rgba_to_rgb(data: bytes, width: int, height: int) -> bytes:
    expected = width * height * 4
    raw = data[:expected]
    out = bytearray(width * height * 3)
    for i in range(width * height):
        out[3 * i] = raw[4 * i]
        out[3 * i + 1] = raw[4 * i + 1]
        out[3 * i + 2] = raw[4 * i + 2]
    return bytes(out)


def _write_depth_preview_png(path: Path, depth: list[float], width: int, height: int, far_z: float) -> None:
    """8-bit false-color preview from the CPU DepthLinear buffer (not a window capture)."""
    rgb = bytearray(width * height * 3)
    lo = 0.0
    hi = max(float(far_z), 1.0)
    for i, value in enumerate(depth):
        if value != value:
            r, g, b = 255, 0, 255
        elif abs(value - far_z) <= 0.05 or value >= far_z - 1e-3:
            r, g, b = 8, 8, 32
        else:
            t = (value - lo) / (hi - lo)
            t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
            # Yellow (near) -> cyan -> blue (far), sentinel already handled.
            r = int(255 * (1.0 - t))
            g = int(255 * (1.0 - 0.35 * t))
            b = int(80 + 175 * t)
        rgb[3 * i] = r
        rgb[3 * i + 1] = g
        rgb[3 * i + 2] = b
    _write_png_rgb(path, width, height, bytes(rgb))


def _unpack_r32(data: bytes, width: int, height: int) -> list[float]:
    expected = width * height
    if len(data) < expected * 4:
        raise RuntimeError(f"DepthLinear buffer is {len(data)} bytes, expected at least {expected * 4}")
    return list(struct.unpack("<" + "f" * expected, data[: expected * 4]))


def _depth_at(depth: list[float], width: int, height: int, x: int, y: int) -> float | None:
    if 0 <= x < width and 0 <= y < height:
        return depth[y * width + x]
    return None


def _sample_window(depth: list[float], width: int, height: int, cx: int, cy: int, size: int) -> dict[str, Any]:
    half = size // 2
    values: list[float] = []
    for y in range(cy - half, cy + half + 1):
        for x in range(cx - half, cx + half + 1):
            value = _depth_at(depth, width, height, x, y)
            if value is not None:
                values.append(value)
    return _stats(values) | {"cx": cx, "cy": cy, "window": size, "count": len(values)}


def _stats(values: list[float]) -> dict[str, Any]:
    finite = [v for v in values if v == v and v not in (float("inf"), float("-inf"))]
    nan_count = sum(1 for v in values if v != v)
    inf_count = sum(1 for v in values if v == float("inf") or v == float("-inf"))
    out: dict[str, Any] = {
        "count": len(values),
        "finite_count": len(finite),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "min": None,
        "max": None,
        "mean": None,
        "median": None,
        "stdev": None,
    }
    if not finite:
        return out
    finite_sorted = sorted(finite)
    mean = sum(finite) / len(finite)
    mid = len(finite_sorted) // 2
    if len(finite_sorted) % 2:
        median = finite_sorted[mid]
    else:
        median = 0.5 * (finite_sorted[mid - 1] + finite_sorted[mid])
    var = sum((v - mean) ** 2 for v in finite) / len(finite)
    out.update(
        {
            "min": finite_sorted[0],
            "max": finite_sorted[-1],
            "mean": mean,
            "median": median,
            "stdev": math.sqrt(var),
        }
    )
    return out


def _radial_theory(z_plane: float, u: float, v: float, fx: float, fy: float, cx: float, cy: float) -> float:
    """Euclidean distance_to_camera for a pixel that hits a plane at z_plane."""
    x = (float(u) + 0.5 - cx) / fx
    y = (float(v) + 0.5 - cy) / fy
    return float(z_plane) * math.sqrt(1.0 + x * x + y * y)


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
                        "root_pass_template": pipeline.get("root_pass_template"),
                        "pipeline_window_handle": pipeline.get("window_handle"),
                        "pass_name": pas.get("name"),
                        "pass_path": pas.get("path"),
                        "pass_hierarchy": pas.get("pass_hierarchy"),
                        "is_resolve": pas.get("is_resolve"),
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
        "width": image.get("width"),
        "height": image.get("height"),
        "format": image.get("format"),
        "sample_count": image.get("sample_count"),
        "is_resolve_pass": slot.get("is_resolve"),
        "size_source_kind": att.get("size_source_kind"),
        "att_name": att.get("name"),
        "att_path": att.get("path"),
        "pipeline_id": slot.get("pipeline_id"),
        "root_pass_type": slot.get("root_pass_type"),
        "root_pass_template": slot.get("root_pass_template"),
        "pipeline_window_handle": slot.get("pipeline_window_handle"),
        "pass_name": slot.get("pass_name"),
    }


def _is_rtt_pipeline(pipeline: dict[str, Any]) -> bool:
    if str(pipeline.get("root_pass_type") or "").endswith("RenderToTexturePass"):
        return True
    if str(pipeline.get("root_pass_template") or "") == "MainPipelineRenderToTexture":
        return True
    tree = pipeline.get("tree") or {}
    return bool(tree.get("is_render_to_texture"))


def _is_linear_depth_slot(slot: dict[str, Any]) -> bool:
    name = str(slot.get("slot") or "")
    att = slot.get("attachment") or {}
    path = str(att.get("path") or slot.get("pass_path") or "")
    if name in {"DepthLinear", "LinearDepth"}:
        return True
    if "DepthToLinear" in path or "LinearDepth" in path:
        return True
    return False


def _is_raw_depth_slot(slot: dict[str, Any]) -> bool:
    if _is_linear_depth_slot(slot):
        return False
    name = str(slot.get("slot") or "")
    fmt = str(((slot.get("attachment") or {}).get("image_descriptor") or {}).get("format") or "")
    if name in {"Depth", "DepthMSAA", "DepthStencil"}:
        return True
    return any(marker in fmt for marker in RAW_DEPTH_FORMAT_MARKERS)


def _wait_for_rtt_compiled(native: Any, log_path: Path) -> dict[str, Any]:
    last_error = "offscreen RTT attachments were not compiled at the declared size"
    for _ in range(RTT_COMPILE_TICK_BUDGET):
        native.tick()
        tree = json.loads(native.dump_live_pass_tree())
        rtt = [p for p in (tree.get("pipelines") or []) if _is_rtt_pipeline(p)]
        if not rtt:
            last_error = "live dump has no RenderToTexturePass pipeline yet"
            continue
        slots = _iter_slots({"pipelines": rtt})
        color = next((s for s in slots if s.get("slot") == "Output" and s.get("is_render_to_texture")), None)
        if color is None:
            color = next((s for s in slots if s.get("slot") == "PipelineOutput"), None)
        depth = next((s for s in slots if _is_linear_depth_slot(s)), None)
        color_desc = _att(color)
        depth_desc = _att(depth)
        if (
            color_desc.get("width") == OFFSCREEN_WIDTH
            and color_desc.get("height") == OFFSCREEN_HEIGHT
            and depth_desc.get("width") == OFFSCREEN_WIDTH
            and depth_desc.get("height") == OFFSCREEN_HEIGHT
        ):
            raw_slots = [_att(s) for s in slots if _is_raw_depth_slot(s)]
            _log(
                log_path,
                "offscreen RTT compiled "
                f"color={color_desc.get('width')}x{color_desc.get('height')} {color_desc.get('format')} "
                f"depth={depth_desc.get('width')}x{depth_desc.get('height')} {depth_desc.get('format')} "
                f"slot={depth_desc.get('slot')} pipeline_id={depth_desc.get('pipeline_id')} "
                f"att_path={depth_desc.get('att_path')}",
            )
            return {
                "tree": tree,
                "color": color_desc,
                "depth": depth_desc,
                "raw_depth_slots": raw_slots,
                "rtt_pipelines": rtt,
            }
        last_error = (
            f"RTT not yet at declared size: color={color_desc.get('width')}x{color_desc.get('height')} "
            f"depth={depth_desc.get('width')}x{depth_desc.get('height')} format={depth_desc.get('format')}"
        )
    raise RuntimeError(last_error)


def _capture(native: Any, log_path: Path, label: str, aov: int, session: int) -> dict[str, Any]:
    pin = {"session": session, "frame_id": int(native.tick_count())}
    capture_id = native.submit_offscreen_readback(VIEW_ID, aov, pin)
    _log(log_path, f"submitted {label} aov={aov} capture_id={capture_id}")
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
            f"{label} size {info.get('width')}x{info.get('height')} != {OFFSCREEN_WIDTH}x{OFFSCREEN_HEIGHT}"
        )
    expected_format = "R8G8B8A8_UNORM" if aov == AOV_COLOR else "R32_FLOAT"
    if info.get("format") != expected_format:
        raise RuntimeError(f"{label} format is {info.get('format')!r}, expected {expected_format}")
    if aov == AOV_DEPTH:
        fmt = str(info.get("format") or "")
        slot = str(info.get("slot_name") or "")
        path = str(info.get("attachment_path") or "")
        hier = info.get("pass_hierarchy") or []
        if fmt in RAW_DEPTH_FORMAT_MARKERS or "S8" in fmt:
            raise RuntimeError(f"{label} is raw depth stencil format {fmt}; refusing to treat it as DepthLinear")
        if slot not in {"DepthLinear", "LinearDepth"} and "Linear" not in slot:
            raise RuntimeError(f"{label} slot_name is {slot!r}, expected DepthLinear/LinearDepth")
        if "DepthToLinear" not in path and "LinearDepth" not in path and "DepthLinear" not in path:
            raise RuntimeError(f"{label} attachment_path {path!r} is not the DepthToLinear/LinearDepth path")
        if not any("DepthPrePass" in str(part) or "DepthToLinear" in str(part) for part in hier):
            _log(log_path, f"warning: {label} pass_hierarchy does not name DepthPrePass/DepthToLinear: {hier}")
    if info.get("buffer") is not None:
        raise RuntimeError("poll_offscreen_readback returned a buffer; pixels must come from copy")
    copied = native.copy_offscreen_readback(capture_id)
    data = bytes(copied.get("data") or b"")
    if not data:
        raise RuntimeError(f"{label} copy_offscreen_readback returned no bytes")
    if not any(data):
        raise RuntimeError(f"{label} readback buffer is all zero")
    record = {k: v for k, v in info.items() if k != "buffer"}
    record["data"] = data
    record["wait_ticks"] = ticks
    record["used_request_frame_capture"] = False
    return record


def _scene_descriptor() -> str:
    if not MAPPING_JSON.is_file():
        raise RuntimeError(f"Cartpole mapping is missing: {MAPPING_JSON}")
    mapping = json.loads(MAPPING_JSON.read_text(encoding="utf-8"))
    if mapping.get("scene_id") != "cartpole":
        raise RuntimeError(f"unexpected mapping scene_id: {mapping.get('scene_id')}")
    objects = [
        {
            "id": CART_ID,
            "path": "/cartpole/cart",
            "visuals": [
                {
                    "product": CARTPOLE_PRODUCT,
                    "position": [0.0, 0.0, 0.0],
                    "quaternion": [0.0, 0.0, 0.0, 1.0],
                    "scale": CART_SCALE,
                }
            ],
        },
        {
            "id": POLE_ID,
            "path": "/cartpole/pole",
            "visuals": [
                {
                    "product": CARTPOLE_PRODUCT,
                    "position": POLE_VISUAL["position"],
                    "quaternion": [0.0, 0.0, 0.0, 1.0],
                    "scale": POLE_VISUAL["scale"],
                }
            ],
        },
        {
            "id": SLIDER_ID,
            "path": "/cartpole/slider",
            "visuals": [
                {
                    "product": CARTPOLE_PRODUCT,
                    "position": SLIDER_VISUAL["position"],
                    "quaternion": [0.0, 0.0, 0.0, 1.0],
                    "scale": SLIDER_VISUAL["scale"],
                }
            ],
        },
        {
            "id": PLANE_ID,
            "path": "/cartpole/oracle_plane",
            "visuals": [
                {
                    "product": CARTPOLE_PRODUCT,
                    "position": [0.0, 0.0, 0.0],
                    "quaternion": [0.0, 0.0, 0.0, 1.0],
                    "scale": PLANE_SCALE,
                }
            ],
        },
    ]
    return json.dumps({"objects": objects})


def _parked_poses() -> dict[str, list[float]]:
    return {name: list(PARK_POS) for name in OBJECT_ORDER}


def _apply_poses(native: Any, poses: dict[str, list[float]], frame_id: int) -> None:
    ids = memoryview(_i64(OBJECT_IDS).tobytes()).cast("q", (len(OBJECT_IDS),))
    flat: list[float] = []
    for name in OBJECT_ORDER:
        flat.extend(poses[name])
    positions = memoryview(_f32(flat).tobytes()).cast("f", (len(OBJECT_ORDER), 3))
    quats = memoryview(_f32([0.0, 0.0, 0.0, 1.0] * len(OBJECT_ORDER)).tobytes()).cast("f", (len(OBJECT_ORDER), 4))
    native.update_transforms(frame_id=frame_id, ids=ids, positions=positions, quaternions=quats)
    for _ in range(POSE_SETTLE_TICKS):
        native.tick()


def _set_projection(native: Any, log_path: Path, near_z: float, far_z: float, label: str) -> dict[str, Any]:
    fx, fy = _fx_fy()
    cx = 0.5 * OFFSCREEN_WIDTH
    cy = 0.5 * OFFSCREEN_HEIGHT
    info = native.set_offscreen_camera_projection(
        VIEW_ID, fx, fy, cx, cy, near_z, far_z, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT
    )
    _log(
        log_path,
        f"projection[{label}] near={info.get('near')} far={info.get('far')} "
        f"reverse_depth={info.get('reverse_depth')} used_custom_frustum={info.get('used_custom_frustum')} "
        f"fx={info.get('fx')} fy={info.get('fy')}",
    )
    for _ in range(POSE_SETTLE_TICKS):
        native.tick()
    return info


def _set_pose(native: Any, log_path: Path, pos: list[float], label: str) -> dict[str, Any]:
    info = native.set_offscreen_camera_pose(VIEW_ID, _f32(pos), _f32(CAMERA_QUAT_W_WORLD))
    _log(
        log_path,
        f"pose[{label}] convention={info.get('input_convention')} quat={info.get('input_quat_name')} "
        f"pos={list(pos)}",
    )
    if info.get("input_convention") != "world" or info.get("input_quat_name") != "quat_w_world":
        raise RuntimeError(f"pose API did not record convention=world / quat_w_world: {info}")
    for _ in range(POSE_SETTLE_TICKS):
        native.tick()
    return info


def _front_face_expected(camera_x: float, body_x: float, half_x: float) -> float:
    """Image-plane distance from camera to the cube face that faces -X (toward a +X-looking camera)."""
    front_x = body_x - half_x
    return front_x - camera_x


def _analyze_depth(
    depth: list[float],
    *,
    width: int,
    height: int,
    fx: float,
    fy: float,
    z_expected: float | None,
    far_z: float,
    label: str,
) -> dict[str, Any]:
    cx = width // 2
    cy = height // 2
    sentinel_eps = max(SENTINEL_ABS_ERR_MAX, 1e-3)
    fg_values: list[float] = []
    bg_values: list[float] = []
    fg_index: list[tuple[int, int, float]] = []
    for y in range(height):
        for x in range(width):
            value = depth[y * width + x]
            if value != value or value in (float("inf"), float("-inf")):
                bg_values.append(value)
                continue
            if value >= far_z - sentinel_eps:
                bg_values.append(value)
            else:
                fg_values.append(value)
                fg_index.append((x, y, value))
    center = _sample_window(depth, width, height, cx, cy, CENTER_WINDOW)
    # Off-axis ring: pixels at ~OFFAXIS_PIXEL_RADIUS from the principal point, still
    # required to be classified as foreground when a large plane fills the FOV.
    offaxis: list[float] = []
    offaxis_radial: list[float] = []
    offaxis_coords: list[list[int]] = []
    for angle_deg in range(0, 360, 30):
        rad = math.radians(angle_deg)
        x = int(round(cx + OFFAXIS_PIXEL_RADIUS * math.cos(rad)))
        y = int(round(cy + OFFAXIS_PIXEL_RADIUS * math.sin(rad)))
        value = _depth_at(depth, width, height, x, y)
        if value is None:
            continue
        offaxis_coords.append([x, y])
        offaxis.append(value)
        if z_expected is not None:
            offaxis_radial.append(_radial_theory(z_expected, x, y, fx, fy, cx, cy))
    corners = []
    for x, y in ((0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)):
        corners.append({"x": x, "y": y, "value": depth[y * width + x]})

    plane_rmse = None
    radial_rmse = None
    plane_center_err = None
    radial_center_theory = None
    if z_expected is not None and center.get("mean") is not None:
        plane_center_err = abs(center["mean"] - z_expected)
        radial_center_theory = _radial_theory(z_expected, cx, cy, fx, fy, cx, cy)
    if z_expected is not None and fg_values:
        plane_rmse = math.sqrt(sum((v - z_expected) ** 2 for v in fg_values) / len(fg_values))
        radial_preds = [_radial_theory(z_expected, x, y, fx, fy, cx, cy) for x, y, _ in fg_index]
        radial_rmse = math.sqrt(
            sum((fg_index[i][2] - radial_preds[i]) ** 2 for i in range(len(fg_index))) / len(fg_index)
        )

    offaxis_stats = _stats(offaxis)
    offaxis_plane_err = None
    offaxis_radial_err = None
    offaxis_radial_mean_theory = None
    if z_expected is not None and offaxis_stats.get("mean") is not None:
        offaxis_plane_err = abs(offaxis_stats["mean"] - z_expected)
        if offaxis_radial:
            offaxis_radial_mean_theory = sum(offaxis_radial) / len(offaxis_radial)
            offaxis_radial_err = abs(offaxis_stats["mean"] - offaxis_radial_mean_theory)

    classification = "unknown"
    if (
        z_expected is not None
        and plane_rmse is not None
        and radial_rmse is not None
        and offaxis_plane_err is not None
        and offaxis_radial_err is not None
        and offaxis_radial_mean_theory is not None
    ):
        # Radial alternative at this ring must differ from the plane value by a
        # clear margin, otherwise the comparison is inconclusive.
        separation = abs(offaxis_radial_mean_theory - z_expected)
        if separation < 0.08:
            classification = "inconclusive_small_separation"
        elif offaxis_plane_err < offaxis_radial_err and plane_rmse < radial_rmse:
            classification = "distance_to_image_plane"
        elif offaxis_radial_err < offaxis_plane_err and radial_rmse < plane_rmse:
            classification = "distance_to_camera_radial"
        else:
            classification = "mixed_or_unclear"

    bg_stats = _stats(bg_values)
    fg_stats = _stats(fg_values)
    sentinel_ok = None
    if bg_stats.get("mean") is not None:
        sentinel_ok = abs(bg_stats["median"] - far_z) <= SENTINEL_ABS_ERR_MAX and bg_stats.get("inf_count", 0) == 0
        # Also reject a 0.0 sentinel.
        if bg_stats["median"] is not None and abs(bg_stats["median"]) <= SENTINEL_ABS_ERR_MAX:
            sentinel_ok = False

    return {
        "label": label,
        "z_expected": z_expected,
        "far": far_z,
        "foreground": fg_stats,
        "background": bg_stats,
        "center_window": center,
        "offaxis_ring": offaxis_stats
        | {
            "pixel_radius": OFFAXIS_PIXEL_RADIUS,
            "coords": offaxis_coords,
            "radial_theory_mean": offaxis_radial_mean_theory,
            "abs_err_vs_plane": offaxis_plane_err,
            "abs_err_vs_radial": offaxis_radial_err,
        },
        "corners": corners,
        "plane_rmse": plane_rmse,
        "radial_rmse": radial_rmse,
        "center_abs_err_vs_plane": plane_center_err,
        "center_radial_theory": radial_center_theory,
        "classification": classification,
        "sentinel_matches_far": sentinel_ok,
        "foreground_pixel_count": len(fg_values),
        "background_pixel_count": len(bg_values),
    }


def _oracle_row(analysis: dict[str, Any], half_x: float, body: str) -> dict[str, Any]:
    center = analysis.get("center_window") or {}
    return {
        "body": body,
        "half_x_m": half_x,
        "z_expected_m": analysis.get("z_expected"),
        "far_m": analysis.get("far"),
        "center_mean_m": center.get("mean"),
        "center_median_m": center.get("median"),
        "center_min_m": center.get("min"),
        "center_max_m": center.get("max"),
        "center_stdev_m": center.get("stdev"),
        "center_abs_err_m": analysis.get("center_abs_err_vs_plane"),
        "center_rel_err": (
            (analysis["center_abs_err_vs_plane"] / analysis["z_expected"])
            if analysis.get("center_abs_err_vs_plane") is not None and analysis.get("z_expected")
            else None
        ),
        "plane_rmse_m": analysis.get("plane_rmse"),
        "radial_rmse_m": analysis.get("radial_rmse"),
        "offaxis_mean_m": (analysis.get("offaxis_ring") or {}).get("mean"),
        "offaxis_abs_err_vs_plane_m": (analysis.get("offaxis_ring") or {}).get("abs_err_vs_plane"),
        "offaxis_abs_err_vs_radial_m": (analysis.get("offaxis_ring") or {}).get("abs_err_vs_radial"),
        "offaxis_radial_theory_mean_m": (analysis.get("offaxis_ring") or {}).get("radial_theory_mean"),
        "classification": analysis.get("classification"),
        "background_median_m": (analysis.get("background") or {}).get("median"),
        "background_pixels": analysis.get("background_pixel_count"),
        "foreground_pixels": analysis.get("foreground_pixel_count"),
        "sentinel_matches_far": analysis.get("sentinel_matches_far"),
    }


def run_r03(evidence: Path = EVIDENCE) -> dict[str, Any]:
    evidence.mkdir(parents=True, exist_ok=True)
    log_path = evidence / "r03.log"
    if log_path.exists():
        log_path.unlink()
    fx, fy = _fx_fy()
    _log(log_path, "R03 DepthLinear unit / sky-sentinel oracle start")
    _log(log_path, f"python={sys.executable} version={sys.version.replace(chr(10), ' ')}")
    _log(
        log_path,
        "input convention=world quat_w_world "
        f"oracle_camera={ORACLE_CAMERA_POS} official_camera={OFFICIAL_CAMERA_POS} "
        f"projection fx={fx:.6f} fy={fy:.6f} near={NEAR_Z} far={FAR_Z} "
        f"size={OFFSCREEN_WIDTH}x{OFFSCREEN_HEIGHT} "
        f"cart_half_x={CART_HALF_X} plane_half_x={PLANE_HALF_X} "
        f"distances={list(ORACLE_DISTANCES)} far_cross={list(FAR_CROSS)}",
    )
    if abs(CART_HALF_X - PLANE_HALF_X) > 1e-12:
        raise RuntimeError("oracle plane X half-thickness must match the official cart half-thickness")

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
    required = [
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
    ]
    missing = [name for name in required if not hasattr(native, name)]
    if missing:
        raise RuntimeError(f"native module is missing {missing}; rebuild IsaacLabBridge.NativeHost")

    already_open = bool(native.is_open())
    created_here = False
    pid = os.getpid()
    frame_id = 1
    result: dict[str, Any] = {
        "pid": pid,
        "already_open": already_open,
        "created_here": False,
        "used_request_frame_capture": False,
        "used_env_step": False,
        "o3de_source_changed": False,
        "offscreen_size": [OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT],
        "pyd": str(pyd),
        "view_id": VIEW_ID,
        "mapping": str(MAPPING_JSON),
        "ok": False,
    }
    gates: list[dict[str, Any]] = []

    def gate(name: str, ok: bool, detail: str) -> None:
        gates.append({"name": name, "ok": bool(ok), "detail": detail})
        _log(log_path, f"GATE {'PASS' if ok else 'FAIL'} {name}: {detail}")
        if not ok:
            raise RuntimeError(f"R03 gate failed: {name}: {detail}")

    try:
        if already_open:
            _log(log_path, "host already open in this process; attaching without Create")
            if native.pid() != pid:
                raise RuntimeError(f"attached host pid {native.pid()} != python pid {pid}")
        else:
            _log(log_path, "creating exclusive host for R03")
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

        for _ in range(STARTUP_TICKS):
            native.tick()
        _log(
            log_path,
            f"startup tick_count={native.tick_count()} scene_ready={native.scene_ready()} "
            f"window={int(native.window_handle() or 0):#x}",
        )
        if int(native.tick_count()) < 1:
            raise RuntimeError("Tick did not advance")

        descriptor = _scene_descriptor()
        generation = native.load_mapped_scene(descriptor)
        _log(
            log_path,
            f"load_mapped_scene generation={generation} objects=cart,pole,slider,oracle_plane "
            f"product={CARTPOLE_PRODUCT}",
        )
        _apply_poses(native, _parked_poses(), frame_id=frame_id)
        frame_id += 1
        for _ in range(SCENE_TICK_BUDGET):
            native.tick()

        native.create_offscreen_view(VIEW_ID, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
        compiled = _wait_for_rtt_compiled(native, log_path)
        tree = compiled["tree"]
        (evidence / "live_pass_tree.json").write_text(json.dumps(tree, indent=2), encoding="utf-8")
        rtt_ids = [p.get("id") for p in compiled["rtt_pipelines"]]
        _log(log_path, f"live RTT pipeline ids (dynamic, not hard-coded): {rtt_ids}")
        depth_desc = compiled["depth"]
        raw_slots = compiled["raw_depth_slots"]
        if depth_desc.get("width") == 1920 or depth_desc.get("height") == 1080:
            raise RuntimeError("offscreen DepthLinear size still matches the window swapchain 1920x1080")
        gate(
            "linear_not_raw",
            depth_desc.get("format") == "R32_FLOAT"
            and depth_desc.get("slot") in {"DepthLinear", "LinearDepth"}
            and depth_desc.get("width") == OFFSCREEN_WIDTH
            and depth_desc.get("height") == OFFSCREEN_HEIGHT
            and (
                "LinearDepth" in str(depth_desc.get("att_path") or "")
                or "DepthToLinear" in str(depth_desc.get("att_path") or "")
                or "DepthLinear" in str(depth_desc.get("att_path") or "")
            )
            and depth_desc.get("format") not in RAW_DEPTH_FORMAT_MARKERS,
            f"slot={depth_desc.get('slot')} format={depth_desc.get('format')} "
            f"size={depth_desc.get('width')}x{depth_desc.get('height')} "
            f"sample_count={depth_desc.get('sample_count')} att_path={depth_desc.get('att_path')} "
            f"pipeline_id={depth_desc.get('pipeline_id')} raw_slots={len(raw_slots)}",
        )

        pose_info = _set_pose(native, log_path, ORACLE_CAMERA_POS, "oracle_origin")
        proj_info = _set_projection(native, log_path, NEAR_Z, FAR_Z, "cartpole_0.1_20")
        reverse_depth = proj_info.get("reverse_depth")
        result["reverse_depth"] = reverse_depth
        result["projection"] = _json_ready({k: v for k, v in proj_info.items() if "4x4" not in k})
        result["pose"] = _json_ready({k: v for k, v in pose_info.items() if "4x4" not in k and "3x" not in k})
        gate(
            "reverse_depth_recorded",
            reverse_depth is True,
            f"set_offscreen_camera_projection returned reverse_depth={reverse_depth}; "
            "the API always uses reverse-Z MakeFrustumMatrixRH and does not expose a reverseDepth=false override",
        )

        oracle_rows: list[dict[str, Any]] = []
        analyses: list[dict[str, Any]] = []
        session = 20

        # --- Multi-distance large-plane oracle at far=20 ---
        for distance in ORACLE_DISTANCES:
            poses = _parked_poses()
            body_x = ORACLE_CAMERA_POS[0] + distance + PLANE_HALF_X
            poses["plane"] = [body_x, ORACLE_CAMERA_POS[1], ORACLE_CAMERA_POS[2]]
            z_expected = _front_face_expected(ORACLE_CAMERA_POS[0], body_x, PLANE_HALF_X)
            if abs(z_expected - distance) > 1e-9:
                raise RuntimeError(f"z_expected {z_expected} != requested distance {distance}")
            _apply_poses(native, poses, frame_id=frame_id)
            frame_id += 1
            label = f"plane_d{distance:.1f}_far{FAR_Z:.0f}"
            captured = _capture(native, log_path, f"depth_{label}", AOV_DEPTH, session=session)
            session += 1
            if captured.get("format") != "R32_FLOAT":
                raise RuntimeError(f"{label} callback m_imageDescriptor format is {captured.get('format')}")
            depth = _unpack_r32(captured["data"], OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
            (evidence / f"{label}.r32").write_bytes(captured["data"])
            _write_depth_preview_png(evidence / f"{label}.png", depth, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT, FAR_Z)
            analysis = _analyze_depth(
                depth,
                width=OFFSCREEN_WIDTH,
                height=OFFSCREEN_HEIGHT,
                fx=fx,
                fy=fy,
                z_expected=z_expected,
                far_z=FAR_Z,
                label=label,
            )
            analyses.append({k: v for k, v in analysis.items()})
            row = _oracle_row(analysis, PLANE_HALF_X, "oracle_plane")
            oracle_rows.append(row)
            _log(
                log_path,
                f"ORACLE {label} z_expected={z_expected:.6f} center_mean={row['center_mean_m']} "
                f"abs_err={row['center_abs_err_m']} rel_err={row['center_rel_err']} "
                f"plane_rmse={row['plane_rmse_m']} radial_rmse={row['radial_rmse_m']} "
                f"offaxis_mean={row['offaxis_mean_m']} class={row['classification']} "
                f"bg_median={row['background_median_m']} bg_pixels={row['background_pixels']}",
            )
            center_ok = (
                row["center_mean_m"] is not None
                and row["center_abs_err_m"] is not None
                and row["center_abs_err_m"] <= ABS_ERR_MAX_M
                and row["center_rel_err"] is not None
                and row["center_rel_err"] <= REL_ERR_MAX
            )
            gate(
                f"plane_distance_{distance}",
                center_ok,
                f"center_mean={row['center_mean_m']} z_expected={z_expected} "
                f"abs_err={row['center_abs_err_m']} rel_err={row['center_rel_err']}",
            )
            class_ok = row["classification"] == "distance_to_image_plane"
            gate(
                f"plane_vs_radial_{distance}",
                class_ok,
                f"classification={row['classification']} plane_rmse={row['plane_rmse_m']} "
                f"radial_rmse={row['radial_rmse_m']} offaxis_vs_plane={row['offaxis_abs_err_vs_plane_m']} "
                f"offaxis_vs_radial={row['offaxis_abs_err_vs_radial_m']} "
                f"radial_theory={row['offaxis_radial_theory_mean_m']}",
            )
            if distance == 2.0:
                color = _capture(native, log_path, f"color_{label}", AOV_COLOR, session=session)
                session += 1
                rgb = _rgba_to_rgb(color["data"], OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
                _write_png_rgb(evidence / f"color_{label}.png", OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT, rgb)

        # --- Official-scale cart on the optical axis (same half-thickness formula) ---
        for distance in (2.0, 5.0):
            poses = _parked_poses()
            body_x = ORACLE_CAMERA_POS[0] + distance + CART_HALF_X
            poses["cart"] = [body_x, ORACLE_CAMERA_POS[1], ORACLE_CAMERA_POS[2]]
            z_expected = _front_face_expected(ORACLE_CAMERA_POS[0], body_x, CART_HALF_X)
            _apply_poses(native, poses, frame_id=frame_id)
            frame_id += 1
            label = f"cart_d{distance:.1f}_far{FAR_Z:.0f}"
            captured = _capture(native, log_path, f"depth_{label}", AOV_DEPTH, session=session)
            session += 1
            depth = _unpack_r32(captured["data"], OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
            (evidence / f"{label}.r32").write_bytes(captured["data"])
            _write_depth_preview_png(evidence / f"{label}.png", depth, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT, FAR_Z)
            analysis = _analyze_depth(
                depth,
                width=OFFSCREEN_WIDTH,
                height=OFFSCREEN_HEIGHT,
                fx=fx,
                fy=fy,
                z_expected=z_expected,
                far_z=FAR_Z,
                label=label,
            )
            analyses.append(analysis)
            row = _oracle_row(analysis, CART_HALF_X, "cart_official_scale")
            oracle_rows.append(row)
            _log(
                log_path,
                f"ORACLE {label} z_expected={z_expected:.6f} center_mean={row['center_mean_m']} "
                f"abs_err={row['center_abs_err_m']} rel_err={row['center_rel_err']} "
                f"bg_median={row['background_median_m']}",
            )
            center_ok = (
                row["center_mean_m"] is not None
                and row["center_abs_err_m"] is not None
                and row["center_abs_err_m"] <= ABS_ERR_MAX_M
                and row["center_rel_err"] is not None
                and row["center_rel_err"] <= REL_ERR_MAX
            )
            gate(
                f"cart_distance_{distance}",
                center_ok,
                f"center_mean={row['center_mean_m']} z_expected={z_expected} "
                f"abs_err={row['center_abs_err_m']} rel_err={row['center_rel_err']}",
            )
            # Official cart is small; at these distances it should leave a sky border.
            if row["background_pixels"]:
                gate(
                    f"cart_sentinel_far20_{distance}",
                    row["sentinel_matches_far"] is True,
                    f"bg_median={row['background_median_m']} far={FAR_Z} pixels={row['background_pixels']}",
                )
            color = _capture(native, log_path, f"color_{label}", AOV_COLOR, session=session)
            session += 1
            rgb = _rgba_to_rgb(color["data"], OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
            _write_png_rgb(evidence / f"color_{label}.png", OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT, rgb)

        # --- Official Cartpole camera pose, cart at the world origin (z_expected = 4.9 m) ---
        official_z = _front_face_expected(OFFICIAL_CAMERA_POS[0], 0.0, CART_HALF_X)
        _set_pose(native, log_path, OFFICIAL_CAMERA_POS, "official_cartpole")
        poses = _parked_poses()
        poses["cart"] = [0.0, 0.0, 0.0]
        _apply_poses(native, poses, frame_id=frame_id)
        frame_id += 1
        label = "cart_official_pose_z4.9_far20"
        captured = _capture(native, log_path, f"depth_{label}", AOV_DEPTH, session=session)
        session += 1
        depth = _unpack_r32(captured["data"], OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
        (evidence / f"{label}.r32").write_bytes(captured["data"])
        _write_depth_preview_png(evidence / f"{label}.png", depth, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT, FAR_Z)
        # The official offset places the cart 2 m below the optical axis, near the
        # bottom of the FOV. Sample the predicted projection of the cart center
        # rather than the image center (which is empty sky).
        # Cart center world (0,0,0), camera (-5,0,2), looking +X, +Y left, +Z up:
        # camera-right = -world Y = 0, camera-up = world Z - cam_z = -2.
        # With v increasing downward, the cart center projects to
        # u = cx + fx * (0) / 4.9? Wait, the plane distance to the *center* is 5.0 m
        # (cart origin), while the front face is 4.9 m. Use 5.0 m for projection.
        cam_to_center = 0.0 - OFFICIAL_CAMERA_POS[0]
        u_cart = (OFFSCREEN_WIDTH * 0.5) + fx * (0.0 - OFFICIAL_CAMERA_POS[1]) * (-1.0) / cam_to_center
        # +Y is left, so world +Y maps to smaller u: u = cx - fx * y / z, y=0.
        v_cart = (OFFSCREEN_HEIGHT * 0.5) - fy * (0.0 - OFFICIAL_CAMERA_POS[2]) / cam_to_center
        u_i, v_i = int(round(u_cart)), int(round(v_cart))
        official_window = _sample_window(depth, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT, u_i, v_i, 7)
        analysis = _analyze_depth(
            depth,
            width=OFFSCREEN_WIDTH,
            height=OFFSCREEN_HEIGHT,
            fx=fx,
            fy=fy,
            z_expected=official_z,
            far_z=FAR_Z,
            label=label,
        )
        analysis["official_cart_window"] = official_window | {"u": u_i, "v": v_i, "u_f": u_cart, "v_f": v_cart}
        if official_window.get("mean") is not None:
            analysis["official_cart_abs_err"] = abs(official_window["mean"] - official_z)
        analyses.append(analysis)
        row = _oracle_row(analysis, CART_HALF_X, "cart_official_pose")
        row["sample_window_mean_m"] = official_window.get("mean")
        row["sample_window_uv"] = [u_i, v_i]
        row["sample_abs_err_m"] = analysis.get("official_cart_abs_err")
        oracle_rows.append(row)
        _log(
            log_path,
            f"ORACLE {label} z_expected={official_z:.6f} predicted_uv=({u_cart:.2f},{v_cart:.2f}) "
            f"window={official_window} abs_err={analysis.get('official_cart_abs_err')} "
            f"bg_median={(analysis.get('background') or {}).get('median')}",
        )
        official_ok = (
            official_window.get("mean") is not None
            and analysis.get("official_cart_abs_err") is not None
            and analysis["official_cart_abs_err"] <= ABS_ERR_MAX_M
        )
        gate(
            "cart_official_pose_4.9",
            official_ok,
            f"predicted_uv=({u_i},{v_i}) window_mean={official_window.get('mean')} "
            f"z_expected={official_z} abs_err={analysis.get('official_cart_abs_err')}",
        )
        color = _capture(native, log_path, f"color_{label}", AOV_COLOR, session=session)
        session += 1
        rgb = _rgba_to_rgb(color["data"], OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
        _write_png_rgb(evidence / f"color_{label}.png", OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT, rgb)

        # Restore the on-axis oracle camera for the far-plane cross checks.
        _set_pose(native, log_path, ORACLE_CAMERA_POS, "oracle_origin_restore")

        # --- Sentinel cross-check: empty scene and plane@5 m under far={20,50,1024} ---
        sentinel_rows: list[dict[str, Any]] = []
        for far_z in FAR_CROSS:
            _set_projection(native, log_path, NEAR_Z, far_z, f"near{NEAR_Z}_far{far_z}")
            # Empty / sky only.
            _apply_poses(native, _parked_poses(), frame_id=frame_id)
            frame_id += 1
            label = f"empty_far{far_z:.0f}"
            captured = _capture(native, log_path, f"depth_{label}", AOV_DEPTH, session=session)
            session += 1
            depth = _unpack_r32(captured["data"], OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
            (evidence / f"{label}.r32").write_bytes(captured["data"])
            _write_depth_preview_png(evidence / f"{label}.png", depth, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT, far_z)
            analysis = _analyze_depth(
                depth,
                width=OFFSCREEN_WIDTH,
                height=OFFSCREEN_HEIGHT,
                fx=fx,
                fy=fy,
                z_expected=None,
                far_z=far_z,
                label=label,
            )
            analyses.append(analysis)
            bg = analysis["background"]
            all_sentinel = (
                analysis["foreground_pixel_count"] == 0
                and bg.get("median") is not None
                and abs(bg["median"] - far_z) <= SENTINEL_ABS_ERR_MAX
                and (bg.get("min") is not None and abs(bg["min"] - far_z) <= SENTINEL_ABS_ERR_MAX)
                and (bg.get("max") is not None and abs(bg["max"] - far_z) <= SENTINEL_ABS_ERR_MAX)
                and bg.get("inf_count", 0) == 0
                and bg.get("nan_count", 0) == 0
                and abs((bg.get("median") or 1.0)) > SENTINEL_ABS_ERR_MAX
            )
            sentinel_rows.append(
                {
                    "label": label,
                    "far_m": far_z,
                    "background_min": bg.get("min"),
                    "background_max": bg.get("max"),
                    "background_median": bg.get("median"),
                    "background_pixels": analysis["background_pixel_count"],
                    "foreground_pixels": analysis["foreground_pixel_count"],
                    "equals_far": all_sentinel,
                    "is_zero": bool(bg.get("median") is not None and abs(bg["median"]) <= SENTINEL_ABS_ERR_MAX),
                    "is_inf": (bg.get("inf_count") or 0) > 0,
                }
            )
            _log(
                log_path,
                f"SENTINEL {label} median={bg.get('median')} min={bg.get('min')} max={bg.get('max')} "
                f"fg_pixels={analysis['foreground_pixel_count']}",
            )
            gate(
                f"empty_sentinel_far_{far_z:g}",
                all_sentinel,
                f"median={bg.get('median')} min={bg.get('min')} max={bg.get('max')} "
                f"expected_far={far_z} fg_pixels={analysis['foreground_pixel_count']}",
            )

            # Same far, with the large plane at 5 m: foreground stays at 5 m, background = far.
            poses = _parked_poses()
            distance = 5.0
            body_x = ORACLE_CAMERA_POS[0] + distance + PLANE_HALF_X
            poses["plane"] = [body_x, ORACLE_CAMERA_POS[1], ORACLE_CAMERA_POS[2]]
            z_expected = _front_face_expected(ORACLE_CAMERA_POS[0], body_x, PLANE_HALF_X)
            _apply_poses(native, poses, frame_id=frame_id)
            frame_id += 1
            label = f"plane_d5.0_far{far_z:.0f}"
            captured = _capture(native, log_path, f"depth_{label}", AOV_DEPTH, session=session)
            session += 1
            depth = _unpack_r32(captured["data"], OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
            (evidence / f"{label}.r32").write_bytes(captured["data"])
            _write_depth_preview_png(evidence / f"{label}.png", depth, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT, far_z)
            analysis = _analyze_depth(
                depth,
                width=OFFSCREEN_WIDTH,
                height=OFFSCREEN_HEIGHT,
                fx=fx,
                fy=fy,
                z_expected=z_expected,
                far_z=far_z,
                label=label,
            )
            analyses.append(analysis)
            row = _oracle_row(analysis, PLANE_HALF_X, "oracle_plane")
            oracle_rows.append(row)
            center_ok = (
                row["center_mean_m"] is not None
                and row["center_abs_err_m"] is not None
                and row["center_abs_err_m"] <= ABS_ERR_MAX_M
            )
            _log(
                log_path,
                f"ORACLE {label} z_expected={z_expected:.6f} center_mean={row['center_mean_m']} "
                f"abs_err={row['center_abs_err_m']} bg_median={row['background_median_m']}",
            )
            gate(
                f"plane_d5_stays_5_at_far_{far_z:g}",
                center_ok,
                f"center_mean={row['center_mean_m']} z_expected={z_expected} abs_err={row['center_abs_err_m']}",
            )
            # At d=5 m the 8 m face still covers the full 320x320 FOV, so there may
            # be no background pixels. The empty-scene captures already close the
            # sentinel; only assert a border if one is actually present.
            if row["background_pixels"]:
                gate(
                    f"plane_d5_border_sentinel_far_{far_z:g}",
                    row["sentinel_matches_far"] is True and not (
                        row["background_median_m"] is not None and abs(row["background_median_m"]) <= SENTINEL_ABS_ERR_MAX
                    ),
                    f"bg_median={row['background_median_m']} far={far_z} pixels={row['background_pixels']}",
                )

        # Freeze A.1 from the measured numbers (not from a guessed formula).
        empty20 = next(r for r in sentinel_rows if r["label"] == "empty_far20")
        a1 = {
            "units": "meters",
            "quantity": "distance_to_image_plane",
            "not_quantity": "distance_to_camera (Euclidean / radial)",
            "raw_attachment": "DepthPrePass / DepthToLinearDepthPass LinearDepth (R32_FLOAT)",
            "includes_reverse_depth_linearization": True,
            "reverse_depth": True,
            "reverse_depth_false_api": False,
            "sentinel_raw": "DepthLinear == far (clear / sky / miss)",
            "sentinel_not": ["0.0", "+inf", "NaN", "garbage"],
            "measured_empty_far20_median": empty20["background_median"],
            "lab_formula": (
                "Let z = DepthLinear (float32 meters, already linearized, already image-plane distance). "
                "Let near, far = Camera.clipping_range. Let miss = (z >= far - eps) with eps ~ 1e-3, "
                "which on this GPU/path was observed as exact equality z == far. "
                "Never rewrite miss to 0.0 unless the user set depth_clipping_behavior='zero'. "
                "distance_to_image_plane = depth = "
                "+inf if miss and behavior=='none' (RTX / O3DE default); "
                "0.0 if miss and behavior=='zero'; "
                "far if miss and behavior=='max'; "
                "else z. "
                "Hit pixels need no scale or offset: z is already meters of image-plane distance."
            ),
            "depth_clipping_behavior_default": "none",
            "distance_to_camera_not_closed": True,
        }
        result.update(
            {
                "ok": True,
                "live_rtt_depth": _json_ready(depth_desc),
                "live_rtt_color": _json_ready(compiled["color"]),
                "raw_depth_slots": _json_ready(raw_slots),
                "oracle_table": _json_ready(oracle_rows),
                "sentinel_table": _json_ready(sentinel_rows),
                "a1_formula": a1,
                "gates": gates,
                "analyses_available": [a["label"] for a in analyses],
            }
        )
        (evidence / "oracle_table.json").write_text(json.dumps(_json_ready(oracle_rows), indent=2), encoding="utf-8")
        (evidence / "sentinel_table.json").write_text(json.dumps(_json_ready(sentinel_rows), indent=2), encoding="utf-8")
        (evidence / "a1_formula.json").write_text(json.dumps(_json_ready(a1), indent=2), encoding="utf-8")
        (evidence / "analyses.json").write_text(json.dumps(_json_ready(analyses), indent=2), encoding="utf-8")
        (evidence / "r03_result.json").write_text(
            json.dumps(_json_ready(result), indent=2, default=str), encoding="utf-8"
        )
        _log(log_path, "R03 author-side probe finished OK")
        return result
    finally:
        try:
            if native.is_open() and hasattr(native, "destroy_offscreen_view"):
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


def test_r03_depth_linear_oracle():
    run_r03()


if __name__ == "__main__":
    run_r03()
