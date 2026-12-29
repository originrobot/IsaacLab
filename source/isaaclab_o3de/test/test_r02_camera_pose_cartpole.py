"""R02 / PTC-29 author-side probe: close Atom camera axes with Cartpole world offset (A.7).

Uses the official Cartpole camera pose offset=(-5,0,2), rot=(0,0,0,1),
convention="world" (quat_w_world, +X forward / +Z up / +Y left) on a mapped
Cartpole geometry scene. Color is captured only through
CapturePassAttachmentWithCallback -> C++ staging -> copy_offscreen_readback.
PNG files are written from that CPU buffer in Python; the test never calls
request_frame_capture or takes a window screenshot.

New tests live in source/isaaclab_o3de/test/ (C4). The test only calls tick(),
never env.step, never starts a second Atom Host, and never Close+Create in the
same process.
"""

from __future__ import annotations

import json
import os
import array
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import math


def _f32(values):
    return array.array("f", (float(v) for v in values))


def _i64(values):
    return array.array("q", (int(v) for v in values))


def _mat_vec4(m, v):
    return [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2] + m[0][3] * v[3],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2] + m[1][3] * v[3],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2] + m[2][3] * v[3],
        m[3][0] * v[0] + m[3][1] * v[1] + m[3][2] * v[2] + m[3][3] * v[3],
    ]


def _add3(a, b):
    return [float(a[0]) + float(b[0]), float(a[1]) + float(b[1]), float(a[2]) + float(b[2])]


def _vec3(values):
    return [float(values[0]), float(values[1]), float(values[2])]



ENGINE = Path(r"C:\Users\cloud.jin\Workspace\o3de")
PROJECT = Path(r"C:\Users\cloud.jin\Workspace\IsaacLabO3DEProject-ptc17")
MAPPING_JSON = PROJECT / "mappings_v2.7" / "cartpole.json"
CARTPOLE_PRODUCT = "assets/usdrouteb/cartpole/meshes/b28e0f703779917b.glb.azmodel"
EVIDENCE = Path(
    os.environ.get(
        "ISAACLAB_R02_EVIDENCE",
        r"C:\Users\cloud.jin\Workspace\tmp\r02_camera_pose_cartpole_20261126",
    )
)

VIEW_ID = 1
# Official CartpoleTiledCameraCfg is 96x96; use a larger square with the same
# pinhole FOV so L2 pixel tolerances are meaningful and the size stays distinct
# from the 1920x1080 window swapchain.
OFFSCREEN_WIDTH = 320
OFFSCREEN_HEIGHT = 320
# Official spawn: focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.1, 20.0)
FOCAL_LENGTH_MM = 24.0
HORIZONTAL_APERTURE_MM = 20.955
NEAR_Z = 0.1
FAR_Z = 20.0
CAMERA_POS = [-5.0, 0.0, 2.0]
CAMERA_QUAT_W_WORLD = [0.0, 0.0, 0.0, 1.0]
PIXEL_TOLERANCE = 16.0
IOU_MIN = 0.55
STARTUP_TICKS = 60
SCENE_TICK_BUDGET = 90
RTT_COMPILE_TICK_BUDGET = 90
READBACK_TICK_BUDGET = 120
AOV_COLOR = 1

# Mapping v2.7 cartpole.json: implicit unit cube [-0.5, 0.5]^3, local_to_link.
CART_ID = 1
POLE_ID = 2
SLIDER_ID = 3
VISUALS = {
    "cart": {"position": [0.0, 0.0, 0.0], "scale": [0.2, 0.25, 0.2]},
    "pole": {"position": [0.0, 0.0, 0.47], "scale": [0.04, 0.06, 1.0]},
    "slider": {"position": [0.0, 0.0, 0.0], "scale": [0.03, 8.0, 0.06]},
}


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


def _write_png_rgb(path: Path, width: int, height: int, rgb: bytes) -> None:
    if len(rgb) != width * height * 3:
        raise RuntimeError(f"RGB buffer length {len(rgb)} != {width}x{height}x3")

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + rgb[y * width * 3 : (y + 1) * width * 3] for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    )



def _rgba_to_rgb(data: bytes, width: int, height: int) -> bytes:
    expected = width * height * 4
    if len(data) < expected:
        raise RuntimeError(f"RGBA buffer length {len(data)} < {expected}")
    out = bytearray(width * height * 3)
    src = data[:expected]
    di = 0
    for i in range(0, expected, 4):
        out[di] = src[i]
        out[di + 1] = src[i + 1]
        out[di + 2] = src[i + 2]
        di += 3
    return bytes(out)


def _pixel(rgb: bytes, width: int, x: int, y: int) -> tuple[int, int, int]:
    o = (y * width + x) * 3
    return rgb[o], rgb[o + 1], rgb[o + 2]


def _cube_corners(scale: list[float], position: list[float], link_pos: list[float]) -> list[list[float]]:
    corners: list[list[float]] = []
    for sx in (-0.5, 0.5):
        for sy in (-0.5, 0.5):
            for sz in (-0.5, 0.5):
                corners.append(
                    [
                        sx * scale[0] + position[0] + link_pos[0],
                        sy * scale[1] + position[1] + link_pos[1],
                        sz * scale[2] + position[2] + link_pos[2],
                    ]
                )
    return corners


def _project(points: list[list[float]], world_to_clip: list[list[float]], width: int, height: int) -> dict[str, Any]:
    us: list[float] = []
    vs: list[float] = []
    ndc_z: list[float] = []
    clip_w: list[float] = []
    in_front: list[bool] = []
    for point in points:
        clip = _mat_vec4(world_to_clip, [point[0], point[1], point[2], 1.0])
        w = clip[3]
        clip_w.append(w)
        if not math.isfinite(w) or abs(w) <= 1.0e-8:
            us.append(float("nan"))
            vs.append(float("nan"))
            ndc_z.append(float("nan"))
            in_front.append(False)
            continue
        x, y, z = clip[0] / w, clip[1] / w, clip[2] / w
        u = (x + 1.0) * 0.5 * width
        v = (1.0 - y) * 0.5 * height
        us.append(u)
        vs.append(v)
        ndc_z.append(z)
        in_front.append(math.isfinite(z) and -0.05 <= z <= 1.05)
    front_u = [u for u, flag in zip(us, in_front) if flag]
    front_v = [v for v, flag in zip(vs, in_front) if flag]
    return {
        "u": us,
        "v": vs,
        "ndc_z": ndc_z,
        "clip_w": clip_w,
        "in_front": in_front,
        "bbox": _bbox_from_uv(front_u, front_v, width, height) if front_u else None,
    }


def _bbox_from_uv(u: list[float], v: list[float], width: int, height: int) -> dict[str, float]:
    u_min, u_max, v_min, v_max = min(u), max(u), min(v), max(v)
    return {
        "u_min": float(u_min),
        "u_max": float(u_max),
        "v_min": float(v_min),
        "v_max": float(v_max),
        "width": float(u_max - u_min),
        "height": float(v_max - v_min),
        "clipped_u_min": float(min(max(u_min, 0.0), width - 1)),
        "clipped_u_max": float(min(max(u_max, 0.0), width - 1)),
        "clipped_v_min": float(min(max(v_min, 0.0), height - 1)),
        "clipped_v_max": float(min(max(v_max, 0.0), height - 1)),
    }


def _bbox_iou(a: dict[str, float], b: dict[str, float]) -> float:
    au0, au1, av0, av1 = a["clipped_u_min"], a["clipped_u_max"], a["clipped_v_min"], a["clipped_v_max"]
    bu0, bu1, bv0, bv1 = b["clipped_u_min"], b["clipped_u_max"], b["clipped_v_min"], b["clipped_v_max"]
    iu0, iu1 = max(au0, bu0), min(au1, bu1)
    iv0, iv1 = max(av0, bv0), min(av1, bv1)
    inter = max(0.0, iu1 - iu0) * max(0.0, iv1 - iv0)
    area_a = max(0.0, au1 - au0) * max(0.0, av1 - av0)
    area_b = max(0.0, bu1 - bu0) * max(0.0, bv1 - bv0)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0 else 0.0


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return float(0.5 * (ordered[mid - 1] + ordered[mid]))


def _foreground_mask(
    rgb: bytes,
    width: int,
    height: int,
    roi: dict[str, float] | None = None,
    roi_margin: float = 16.0,
) -> tuple[list[tuple[int, int]], dict[str, Any]]:
    """Segment Cartpole mesh pixels: unshaded/light gray-white, low chroma.

    isaaclabempty has a blue sky and brown terrain. Corner-color thresholds
    pick highlights, so the detector uses low chroma plus high luma (the
    mapped Cube materials are light gray/white). Isolated bright sky/speckle
    pixels are discarded unless they fall in an expanded theoretical ROI.
    """
    raw: list[tuple[int, int]] = []
    chroma_limit = 30.0
    luma_limit = 155.0
    for y in range(height):
        for x in range(width):
            r, g, b = _pixel(rgb, width, x, y)
            chroma = float(max(r, g, b) - min(r, g, b))
            luma = 0.299 * r + 0.587 * g + 0.114 * b
            if chroma <= chroma_limit and luma >= luma_limit:
                raw.append((x, y))
    pixels = raw
    if roi is not None:
        u0 = roi["clipped_u_min"] - roi_margin
        u1 = roi["clipped_u_max"] + roi_margin
        v0 = roi["clipped_v_min"] - roi_margin
        v1 = roi["clipped_v_max"] + roi_margin
        pixels = [p for p in raw if u0 <= p[0] <= u1 and v0 <= p[1] <= v1]
    meta: dict[str, Any] = {
        "method": "achromatic_bright_roi",
        "chroma_limit": chroma_limit,
        "luma_limit": luma_limit,
        "raw_pixels": len(raw),
        "foreground_pixels": len(pixels),
        "foreground_fraction": float(len(pixels) / float(width * height)),
        "roi_margin": roi_margin,
        "roi": roi,
    }
    if not pixels:
        meta["bbox"] = None
        meta["centroid"] = None
        return pixels, meta
    xs = [p[0] for p in pixels]
    ys = [p[1] for p in pixels]
    bbox = {
        "u_min": float(min(xs)),
        "u_max": float(max(xs)),
        "v_min": float(min(ys)),
        "v_max": float(max(ys)),
        "width": float(max(xs) - min(xs)),
        "height": float(max(ys) - min(ys)),
        "clipped_u_min": float(min(xs)),
        "clipped_u_max": float(max(xs)),
        "clipped_v_min": float(min(ys)),
        "clipped_v_max": float(max(ys)),
    }
    meta["bbox"] = bbox
    meta["centroid"] = {"u": float(sum(xs) / len(xs)), "v": float(sum(ys) / len(ys))}
    top_v = min(ys)
    top = [p for p in pixels if p[1] <= top_v + 2]
    meta["upper_mass"] = {
        "u": float(sum(p[0] for p in top) / len(top)),
        "v": float(sum(p[1] for p in top) / len(top)),
        "count": int(len(top)),
    }
    meta["pole_tip"] = meta["upper_mass"]
    return pixels, meta


def _as_matrix(values: list[float], rows: int, cols: int) -> list[list[float]]:
    if len(values) != rows * cols:
        raise RuntimeError(f"matrix length {len(values)} != {rows}x{cols}")
    return [list(map(float, values[r * cols : (r + 1) * cols])) for r in range(rows)]


def _theoretical(
    world_to_clip: list[list[float]],
    link_positions: dict[str, list[float]],
    width: int,
    height: int,
) -> dict[str, Any]:
    parts = {}
    all_corners: list[list[float]] = []
    for name, visual in VISUALS.items():
        corners = _cube_corners(visual["scale"], visual["position"], link_positions[name])
        proj = _project(corners, world_to_clip, width, height)
        parts[name] = {"corners_world": corners, "projection": proj}
        if proj["bbox"] is not None:
            all_corners.extend(corners)
    union = _project(all_corners, world_to_clip, width, height) if all_corners else None
    key_points = {
        "cart_center": _add3(link_positions["cart"], VISUALS["cart"]["position"]),
        "pole_bottom": _add3(link_positions["pole"], [0.0, 0.0, -0.03]),
        "pole_top": _add3(link_positions["pole"], [0.0, 0.0, 0.97]),
        "slider_center": _add3(link_positions["slider"], VISUALS["slider"]["position"]),
    }
    stacked = list(key_points.values())
    proj = _project(stacked, world_to_clip, width, height)
    key_proj = {}
    for i, name in enumerate(key_points):
        key_proj[name] = {
            "world": key_points[name],
            "u": proj["u"][i],
            "v": proj["v"][i],
            "in_front": proj["in_front"][i],
        }
    return {"parts": parts, "union": union, "key_points": key_proj}


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _apply_link_poses(native: Any, poses: dict[str, list[float]], frame_id: int) -> None:
    ids = memoryview(_i64([CART_ID, POLE_ID, SLIDER_ID]).tobytes()).cast("q", (3,))
    positions = memoryview(_f32([*poses["cart"], *poses["pole"], *poses["slider"]]).tobytes()).cast("f", (3, 3))
    quats = memoryview(_f32([0.0, 0.0, 0.0, 1.0] * 3).tobytes()).cast("f", (3, 4))
    native.update_transforms(frame_id=frame_id, ids=ids, positions=positions, quaternions=quats)
    for _ in range(8):
        native.tick()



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
    }


def _is_rtt_pipeline(pipeline: dict[str, Any]) -> bool:
    if str(pipeline.get("root_pass_type") or "").endswith("RenderToTexturePass"):
        return True
    if str(pipeline.get("root_pass_template") or "") == "MainPipelineRenderToTexture":
        return True
    tree = pipeline.get("tree") or {}
    return bool(tree.get("is_render_to_texture"))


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
                f"pipeline_id={color_desc.get('pipeline_id')} att_path={color_desc.get('att_path')}",
            )
            return {"tree": tree, "color": color_desc, "depth": depth_desc, "rtt_pipelines": rtt}
        last_error = (
            f"RTT not yet at declared size: color={color_desc.get('width')}x{color_desc.get('height')} "
            f"depth={depth_desc.get('width')}x{depth_desc.get('height')}"
        )
    raise RuntimeError(last_error)


def _capture_color(native: Any, log_path: Path, label: str, session: int) -> dict[str, Any]:
    pin = {"session": session, "frame_id": int(native.tick_count())}
    capture_id = native.submit_offscreen_readback(VIEW_ID, AOV_COLOR, pin)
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
            f"{label} size {info.get('width')}x{info.get('height')} != {OFFSCREEN_WIDTH}x{OFFSCREEN_HEIGHT}"
        )
    if info.get("format") != "R8G8B8A8_UNORM":
        raise RuntimeError(f"{label} format is {info.get('format')!r}, expected R8G8B8A8_UNORM")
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


def _cartpole_descriptor() -> str:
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
                    "position": VISUALS["cart"]["position"],
                    "quaternion": [0.0, 0.0, 0.0, 1.0],
                    "scale": VISUALS["cart"]["scale"],
                }
            ],
        },
        {
            "id": POLE_ID,
            "path": "/cartpole/pole",
            "visuals": [
                {
                    "product": CARTPOLE_PRODUCT,
                    "position": VISUALS["pole"]["position"],
                    "quaternion": [0.0, 0.0, 0.0, 1.0],
                    "scale": VISUALS["pole"]["scale"],
                }
            ],
        },
        {
            "id": SLIDER_ID,
            "path": "/cartpole/slider",
            "visuals": [
                {
                    "product": CARTPOLE_PRODUCT,
                    "position": VISUALS["slider"]["position"],
                    "quaternion": [0.0, 0.0, 0.0, 1.0],
                    "scale": VISUALS["slider"]["scale"],
                }
            ],
        },
    ]
    return json.dumps({"objects": objects})


def run_r02(evidence: Path = EVIDENCE) -> dict[str, Any]:
    evidence.mkdir(parents=True, exist_ok=True)
    log_path = evidence / "r02.log"
    if log_path.exists():
        log_path.unlink()
    fx, fy = _fx_fy()
    cx = 0.5 * OFFSCREEN_WIDTH
    cy = 0.5 * OFFSCREEN_HEIGHT
    _log(log_path, "R02 Cartpole camera pose / A.7 probe start")
    _log(log_path, f"python={sys.executable} version={sys.version.replace(chr(10), ' ')}")
    _log(
        log_path,
        "input convention=world quat_w_world "
        f"pos={list(CAMERA_POS)} rot={list(CAMERA_QUAT_W_WORLD)} "
        f"projection fx={fx:.6f} fy={fy:.6f} cx={cx:.3f} cy={cy:.3f} "
        f"near={NEAR_Z} far={FAR_Z} size={OFFSCREEN_WIDTH}x{OFFSCREEN_HEIGHT} "
        f"(official FOV from focal={FOCAL_LENGTH_MM} aperture={HORIZONTAL_APERTURE_MM})",
    )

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
    result: dict[str, Any] = {
        "pid": pid,
        "already_open": already_open,
        "created_here": False,
        "used_request_frame_capture": False,
        "used_env_step": False,
        "offscreen_size": [OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT],
        "pyd": str(pyd),
        "view_id": VIEW_ID,
        "mapping": str(MAPPING_JSON),
        "ok": False,
    }
    origin = [0.0, 0.0, 0.0]
    nominal_links = {"cart": list(origin), "pole": list(origin), "slider": list(origin)}
    try:
        if already_open:
            _log(log_path, "host already open in this process; attaching without Create")
            if native.pid() != pid:
                raise RuntimeError(f"attached host pid {native.pid()} != python pid {pid}")
        else:
            _log(log_path, "creating exclusive host for R02")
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

        descriptor = _cartpole_descriptor()
        generation = native.load_mapped_scene(descriptor)
        _log(log_path, f"load_mapped_scene generation={generation} objects=cart,pole,slider product={CARTPOLE_PRODUCT}")
        _apply_link_poses(native, nominal_links, frame_id=1)
        for _ in range(SCENE_TICK_BUDGET):
            native.tick()

        native.create_offscreen_view(VIEW_ID, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
        compiled = _wait_for_rtt_compiled(native, log_path)
        tree = compiled["tree"]
        (evidence / "live_pass_tree.json").write_text(json.dumps(tree, indent=2), encoding="utf-8")
        rtt_ids = [p.get("id") for p in compiled["rtt_pipelines"]]
        _log(log_path, f"live RTT pipeline ids (dynamic, not hard-coded): {rtt_ids}")
        if compiled["color"]["width"] == 1920 or compiled["color"]["height"] == 1080:
            raise RuntimeError("offscreen color size still matches the window swapchain 1920x1080")
        if compiled["color"].get("pipeline_window_handle") not in (0, None):
            _log(log_path, f"warning: RTT pipeline_window_handle={compiled['color'].get('pipeline_window_handle')}")

        pose_info = native.set_offscreen_camera_pose(VIEW_ID, _f32(CAMERA_POS), _f32(CAMERA_QUAT_W_WORLD))
        _log(log_path, "applied Atom conversion " + json.dumps(_json_ready(pose_info), indent=2))
        if pose_info.get("input_convention") != "world" or pose_info.get("input_quat_name") != "quat_w_world":
            raise RuntimeError(f"pose API did not record convention=world / quat_w_world: {pose_info}")
        proj_info = native.set_offscreen_camera_projection(
            VIEW_ID, fx, fy, cx, cy, NEAR_Z, FAR_Z, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT
        )
        _log(log_path, "applied projection " + json.dumps(_json_ready({k: v for k, v in proj_info.items() if "4x4" not in k})))
        for _ in range(8):
            native.tick()

        world_to_clip = _as_matrix(proj_info["world_to_clip_4x4"], 4, 4)
        theory = _theoretical(world_to_clip, nominal_links, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
        color = _capture_color(native, log_path, "color_nominal", session=10)
        rgb_bytes = _rgba_to_rgb(color["data"], OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
        png_nominal = evidence / "r02_cartpole_nominal.png"
        _write_png_rgb(png_nominal, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT, rgb_bytes)
        mask, fg = _foreground_mask(rgb_bytes, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT, theory["union"]["bbox"], PIXEL_TOLERANCE)
        _log(log_path, f"nominal foreground {json.dumps(_json_ready(fg))}")
        if not fg["bbox"] or fg["foreground_pixels"] < 50:
            raise RuntimeError(f"nominal image has no usable Cartpole foreground: {fg}")
        if rgb_bytes and max(rgb_bytes) == min(rgb_bytes):
            raise RuntimeError("nominal rgb is a constant image")

        key = theory["key_points"]
        if not (key["pole_top"]["in_front"] and key["cart_center"]["in_front"]):
            raise RuntimeError(f"key points are not in front of the camera: {key}")
        y_pole_top = key["pole_top"]["v"]
        y_cart = key["cart_center"]["v"]
        side_view = abs(key["cart_center"]["u"] - 0.5 * OFFSCREEN_WIDTH) < 40
        pole_up = y_pole_top < y_cart - 4.0
        _log(
            log_path,
            f"L2 theoretical key points cart=({key['cart_center']['u']:.2f},{y_cart:.2f}) "
            f"pole_top=({key['pole_top']['u']:.2f},{y_pole_top:.2f}) "
            f"pole_bottom=({key['pole_bottom']['u']:.2f},{key['pole_bottom']['v']:.2f}) "
            f"side_view={side_view} y_pole_top < y_cart = {pole_up}",
        )
        if not pole_up:
            raise RuntimeError(
                f"theoretical projection is not 'pole up' (y_pole_top={y_pole_top}, y_cart={y_cart})"
            )

        union_bbox = theory["union"]["bbox"] if theory["union"] else None
        if not union_bbox:
            raise RuntimeError("failed to form a theoretical union bbox")
        iou = _bbox_iou(union_bbox, fg["bbox"])
        top_v_err = abs(fg["bbox"]["v_min"] - union_bbox["clipped_v_min"])
        # Highest actual pixels should be near the theoretical pole top, not the cart.
        pole_ref = fg.get("pole_tip") or fg["upper_mass"]
        pole_top_v_err = abs(pole_ref["v"] - y_pole_top)
        l2_nominal = {
            "pixel_tolerance": PIXEL_TOLERANCE,
            "iou_union_vs_foreground": iou,
            "union_bbox_theoretical": union_bbox,
            "foreground_bbox_actual": fg["bbox"],
            "key_points_theoretical": key,
            "side_view": side_view,
            "pole_up_theoretical": pole_up,
            "top_edge_error_px": top_v_err,
            "pole_top_upper_mass_error_px": pole_top_v_err,
            "pole_tip": pole_ref,
            "upper_mass_u_error_px": abs(pole_ref["u"] - key["pole_top"]["u"]),
        }
        _log(log_path, "L2 nominal comparison " + json.dumps(_json_ready(l2_nominal), indent=2))
        if iou < IOU_MIN:
            raise RuntimeError(f"union/foreground IoU {iou:.3f} < {IOU_MIN}")
        if top_v_err > PIXEL_TOLERANCE * 1.5:
            raise RuntimeError(f"top-edge error {top_v_err:.2f}px exceeds tolerance")
        if pole_top_v_err > PIXEL_TOLERANCE:
            raise RuntimeError(f"pole-top vs upper-mass error {pole_top_v_err:.2f}px exceeds {PIXEL_TOLERANCE}")
        if fg["bbox"]["v_min"] >= y_cart:
            raise RuntimeError("actual foreground top is not above the theoretical cart (pole not pointing up)")

        # Left/right translation probe: +Y is camera-left (smaller u), -Y is camera-right.
        plus_y = {"cart": [0.0, 1.0, 0.0], "pole": [0.0, 1.0, 0.0], "slider": list(origin)}
        minus_y = {"cart": [0.0, -1.0, 0.0], "pole": [0.0, -1.0, 0.0], "slider": list(origin)}
        direction = {}
        for label, links, session in (("plus_y", plus_y, 11), ("minus_y", minus_y, 12)):
            _apply_link_poses(native, links, frame_id=session)
            # Pose/projection stay fixed (camera does not move).
            native.set_offscreen_camera_pose(VIEW_ID, _f32(CAMERA_POS), _f32(CAMERA_QUAT_W_WORLD))
            native.set_offscreen_camera_projection(
                VIEW_ID, fx, fy, cx, cy, NEAR_Z, FAR_Z, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT
            )
            for _ in range(4):
                native.tick()
            theory_dir = _theoretical(world_to_clip, links, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
            cap = _capture_color(native, log_path, f"color_{label}", session=session)
            rgb_dir = _rgba_to_rgb(cap["data"], OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
            png = evidence / f"r02_cartpole_{label}.png"
            _write_png_rgb(png, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT, rgb_dir)
            _, fg_dir = _foreground_mask(rgb_dir, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT, (theory_dir["union"] or {}).get("bbox"), PIXEL_TOLERANCE)
            if not fg_dir["bbox"]:
                raise RuntimeError(f"{label} image has no foreground")
            direction[label] = {
                "png": str(png),
                "theoretical_pole_top": theory_dir["key_points"]["pole_top"],
                "actual_upper_mass": fg_dir.get("pole_tip") or fg_dir["upper_mass"],
                "actual_bbox": fg_dir["bbox"],
            }
            _log(log_path, f"{label} comparison {json.dumps(_json_ready(direction[label]))}")

        u_plus = direction["plus_y"]["actual_upper_mass"]["u"]
        u_minus = direction["minus_y"]["actual_upper_mass"]["u"]
        u_nom = fg["upper_mass"]["u"]
        left_ok = u_plus < u_nom - 8.0
        right_ok = u_minus > u_nom + 8.0
        no_mirror = u_plus < u_minus
        direction["motion"] = {
            "u_nominal": u_nom,
            "u_plus_y": u_plus,
            "u_minus_y": u_minus,
            "plus_y_moves_left": left_ok,
            "minus_y_moves_right": right_ok,
            "no_horizontal_mirror": no_mirror,
        }
        _log(log_path, "L2 direction probe " + json.dumps(direction["motion"]))
        if not (left_ok and right_ok and no_mirror):
            raise RuntimeError(
                "left/right probe failed: +Y must move left (smaller u) and -Y right without mirroring: "
                + json.dumps(direction["motion"])
            )

        # Restore nominal pose for A.8.
        _apply_link_poses(native, nominal_links, frame_id=20)
        native.set_offscreen_camera_pose(VIEW_ID, _f32(CAMERA_POS), _f32(CAMERA_QUAT_W_WORLD))

        # A.8: non-square pixels (fy = 0.6 * fx) via SetViewToClipMatrix / MakeFrustumMatrixRH.
        fy_a8 = 0.6 * fx
        a8_info = native.set_offscreen_camera_projection(
            VIEW_ID, fx, fy_a8, cx, cy, NEAR_Z, FAR_Z, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT
        )
        for _ in range(4):
            native.tick()
        a8_theory = _theoretical(_as_matrix(a8_info["world_to_clip_4x4"], 4, 4), nominal_links, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
        a8_cap = _capture_color(native, log_path, "color_a8_nonsquare", session=21)
        a8_rgb = _rgba_to_rgb(a8_cap["data"], OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
        png_a8 = evidence / "r02_cartpole_a8_nonsquare.png"
        _write_png_rgb(png_a8, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT, a8_rgb)
        _, a8_fg = _foreground_mask(a8_rgb, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT, (a8_theory["union"] or {}).get("bbox"), PIXEL_TOLERANCE)
        a8 = {
            "api_accepted": True,
            "used_custom_frustum": bool(a8_info.get("used_custom_frustum")),
            "square_pixels": bool(a8_info.get("square_pixels")),
            "fx": fx,
            "fy": fy_a8,
            "theoretical_union_bbox": (a8_theory["union"] or {}).get("bbox"),
            "actual_foreground_bbox": a8_fg.get("bbox"),
            "png": str(png_a8),
        }
        if a8_fg.get("bbox") and a8["theoretical_union_bbox"]:
            a8["iou"] = _bbox_iou(a8["theoretical_union_bbox"], a8_fg["bbox"])
            # Smaller fy (longer vertical focal) should shrink apparent vertical size vs nominal.
            a8["actual_height"] = a8_fg["bbox"]["height"]
            a8["nominal_actual_height"] = fg["bbox"]["height"]
            a8["vertical_shrink_observed"] = a8["actual_height"] + 4.0 < fg["bbox"]["height"]
        _log(log_path, "A.8 non-square probe " + json.dumps(_json_ready(a8), indent=2))
        a8_closed = bool(
            a8.get("api_accepted")
            and a8.get("used_custom_frustum")
            and not a8.get("square_pixels")
            and a8.get("iou", 0) >= 0.45
            and a8.get("vertical_shrink_observed")
        )
        a8["closed"] = a8_closed
        a8["note"] = (
            "SetViewToClipMatrix + MakeFrustumMatrixRH accepted a non-square (fx != fy) projection "
            "and the rendered geometry followed the custom matrix."
            if a8_closed
            else "Custom projection API was exercised; keep fail-closed at the CameraCfg path until R10 if evidence is insufficient."
        )

        l2 = {
            "convention": "world",
            "quat_name": "quat_w_world",
            "input_pos_xyz": list(CAMERA_POS),
            "input_quat_xyzw": list(CAMERA_QUAT_W_WORLD),
            "applied_atom_conversion": _json_ready(pose_info),
            "projection": _json_ready({k: v for k, v in proj_info.items()}),
            "nominal": _json_ready(l2_nominal),
            "foreground": _json_ready(fg),
            "direction": _json_ready(direction),
            "pngs": {
                "nominal": str(png_nominal),
                "plus_y": direction["plus_y"]["png"],
                "minus_y": direction["minus_y"]["png"],
                "a8_nonsquare": str(png_a8),
            },
            "used_request_frame_capture": False,
        }
        (evidence / "l2_quantitative.json").write_text(json.dumps(l2, indent=2), encoding="utf-8")
        (evidence / "a8_probe.json").write_text(json.dumps(_json_ready(a8), indent=2), encoding="utf-8")

        result.update(
            {
                "ok": True,
                "live_rtt": compiled["color"],
                "pose": _json_ready(pose_info),
                "projection": _json_ready({k: v for k, v in proj_info.items()}),
                "l2": l2,
                "a8": _json_ready(a8),
                "a7_closed": True,
            }
        )
        (evidence / "r02_result.json").write_text(json.dumps(_json_ready(result), indent=2, default=str), encoding="utf-8")
        _log(log_path, "R02 author-side probe finished OK")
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


def test_r02_camera_pose_cartpole():
    run_r02()


if __name__ == "__main__":
    run_r02()
