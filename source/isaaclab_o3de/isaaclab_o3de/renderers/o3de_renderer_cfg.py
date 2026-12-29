# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the O3DE RTX-standard renderer (Phase 1 / 1b).

Phase 1 delivered ``rgb`` / ``rgba``. Phase 1b (R13) additionally declares
``depth`` and ``distance_to_image_plane``. R14 adds a configurable VRAM /
resource cap (appendix A.18) and documents the serial single-View strategy
for ``num_envs>1``. R16 additionally declares ``rgb_hdr`` (3ch float32).
R18 additionally declares ``semantic_segmentation`` and
``instance_segmentation`` after a live A.17-verified ID pass.
Colorize on is 4ch uint8; colorize off is 1ch int32. Labels come from
baked ``isaaclab_o3de`` robot mapping, not a UsdSemantics.LabelsAPI
runtime. ``instance_id_segmentation_fast`` remains undeclared.
This is not a tiled render product. This module must remain importable
without Kit / ``isaacsim``.
"""

from __future__ import annotations

from dataclasses import field
from typing import Any, ClassVar, Literal

import warp as wp

from isaaclab.renderers import RenderBufferKind, RenderBufferSpec
from isaaclab.renderers.renderer_cfg import RendererCfg
from isaaclab.utils import configclass

_SEGMENTATION_KINDS = {
    RenderBufferKind.SEMANTIC_SEGMENTATION.value,
    RenderBufferKind.INSTANCE_SEGMENTATION.value,
    RenderBufferKind.INSTANCE_ID_SEGMENTATION_FAST.value,
}

_SEGMENTATION_FIELD_DEFAULTS: dict[str, Any] = {
    "semantic_filter": "*:*",
    "colorize_semantic_segmentation": True,
    "colorize_instance_segmentation": True,
    "colorize_instance_id_segmentation": True,
    "semantic_segmentation_mapping": {},
}

_APERTURE_OFFSET_EPS = 1e-4


def _is_unresolved_renderer_preset(renderer_cfg: object) -> bool:
    """Return True when a camera still carries an unresolved renderer PresetCfg."""
    if renderer_cfg is None:
        return False
    name = type(renderer_cfg).__name__
    if name == "MultiBackendRendererCfg":
        return True
    try:
        from isaaclab_tasks.utils.hydra import PresetCfg
    except ImportError:
        return False
    return isinstance(renderer_cfg, PresetCfg)


def _is_fisheye_spawn(spawn: object) -> bool:
    """Return True when *spawn* is a FisheyeCameraCfg (import is optional)."""
    if spawn is None:
        return False
    try:
        from isaaclab.sim import FisheyeCameraCfg
    except ImportError:
        FisheyeCameraCfg = None  # type: ignore[misc, assignment]
    if FisheyeCameraCfg is not None and isinstance(spawn, FisheyeCameraCfg):
        return True
    return type(spawn).__name__ == "FisheyeCameraCfg"


def _distortion_is_requested(distortion: object) -> bool:
    """Return True when a lens-distortion model is present and not a zero no-op."""
    if distortion is None:
        return False
    apply = getattr(distortion, "apply_lens_distortion", True)
    if apply:
        return True
    for name, value in vars(distortion).items():
        if name.startswith("__"):
            continue
        if name in {"model", "apply_lens_distortion"}:
            continue
        if isinstance(value, (int, float)) and abs(float(value)) > 0.0:
            return True
    return False


def assert_resolved_o3de_renderer_cfg(renderer_cfg: object) -> "O3DERendererCfg":
    """Fail-closed if *renderer_cfg* is not a resolved :class:`O3DERendererCfg`."""
    if renderer_cfg is None:
        raise ValueError("CameraCfg.renderer_cfg is missing; refusing to start.")
    if isinstance(renderer_cfg, O3DERendererCfg):
        return renderer_cfg
    if _is_unresolved_renderer_preset(renderer_cfg):
        raise ValueError(
            "CameraCfg.renderer_cfg is still an unresolved MultiBackendRendererCfg; "
            "select renderer=o3de so the preset resolves to O3DERendererCfg."
        )
    raise ValueError(
        "CameraCfg.renderer_cfg must be O3DERendererCfg after preset resolution, "
        f"got {type(renderer_cfg).__name__}."
    )


def reject_simple_shading_data_types(data_types: object) -> None:
    """Fail-closed when a camera requests a simple_shading_* AOV.

    Official CameraCfg.validate_config already rejects undeclared AOVs, but that
    hook calls original() first. This check lives on O3DERendererCfg so a hydra
    or construction path that reaches validate_camera_cfg (or O3DERenderer
    prepare/create/set_outputs) cannot sneak a simple_shading_* kind through.
    These kinds are not added to supported_output_types() and are not claimed
    MDL-equivalent.
    """
    names = list(data_types or ())
    unsupported = [str(name) for name in names if str(name).startswith("simple_shading_")]
    if unsupported:
        raise ValueError(
            "CameraCfg.data_types includes "
            f"{unsupported}; simple_shading_* is not supported by O3DERendererCfg "
            "in Phase 1 and is not claimed MDL-equivalent; refusing to start."
        )


_SKIP_WALK_MODULE_PREFIXES = ("numpy", "torch", "warp", "pxr", "usd", "omni", "pxr.")
_MAX_VISUAL_MATERIAL_WALK_DEPTH = 8


def _module_is_skipped(module: str) -> bool:
    return any(module == prefix or module.startswith(prefix + ".") for prefix in _SKIP_WALK_MODULE_PREFIXES)


def _is_asset_visual_material_cfg(obj: object) -> bool:
    cls = type(obj)
    module = getattr(cls, "__module__", "") or ""
    if cls.__name__ == "VisualMaterialCfg" and "assets.visual_material" in module:
        return True
    class_type = getattr(obj, "class_type", None)
    if isinstance(class_type, type):
        type_module = getattr(class_type, "__module__", "") or ""
        if class_type.__name__ == "VisualMaterial" and "assets.visual_material" in type_module:
            return True
    if isinstance(class_type, str) and "visual_material:VisualMaterial" in class_type.replace(" ", ""):
        return True
    return False


def _is_visual_material_asset(obj: object) -> bool:
    cls = type(obj)
    module = getattr(cls, "__module__", "") or ""
    return cls.__name__ == "VisualMaterial" and "assets.visual_material" in module


def _is_visual_material_batch(obj: object) -> bool:
    return type(obj).__name__ == "VisualMaterialBatch"


def _is_randomize_visual_material(obj: object) -> bool:
    name = getattr(obj, "__name__", None) or type(obj).__name__
    if name == "randomize_visual_material":
        return True
    if isinstance(obj, str) and "randomize_visual_material" in obj:
        return True
    func = getattr(obj, "func", None)
    if func is not None and func is not obj:
        if _is_randomize_visual_material(func):
            return True
    return False


def _looks_like_render_context(obj: object) -> bool:
    name = type(obj).__name__
    return name == "RenderContext" or (
        hasattr(obj, "finalize_consumers") and hasattr(obj, "_visual_materials")
    )


def _child_attrs(obj: object) -> list[tuple[str, object]]:
    items: list[tuple[str, object]] = []
    seen: set[str] = set()

    def add(name: str, value: object) -> None:
        if name in seen:
            return
        seen.add(name)
        items.append((name, value))

    if _looks_like_render_context(obj):
        add("_visual_materials", getattr(obj, "_visual_materials", None))
        add("_visual_material_batches", getattr(obj, "_visual_material_batches", None))
    raw = getattr(obj, "__dict__", None)
    if isinstance(raw, dict):
        for name, value in raw.items():
            if name.startswith("__"):
                continue
            add(name, value)
    try:
        from dataclasses import fields, is_dataclass

        if is_dataclass(obj) and not isinstance(obj, type):
            for field in fields(obj):
                try:
                    add(field.name, getattr(obj, field.name))
                except Exception:  # noqa: BLE001
                    continue
    except Exception:  # noqa: BLE001
        pass
    slots = getattr(type(obj), "__slots__", ())
    for slot in slots or ():
        if slot in {"__dict__", "__weakref__"}:
            continue
        try:
            add(slot, getattr(obj, slot))
        except Exception:  # noqa: BLE001
            continue
    return items


def collect_visual_material_reasons(root: object, *, path: str = "$") -> list[str]:
    """Return human-readable reasons if VisualMaterial usage is visible on *root*."""
    reasons: list[str] = []
    seen: set[int] = set()

    def walk(obj: object, here: str, depth: int) -> None:
        if obj is None or depth > _MAX_VISUAL_MATERIAL_WALK_DEPTH:
            return
        if isinstance(obj, (int, float, bool, bytes, bytearray, complex)):
            return
        ident = id(obj)
        if ident in seen:
            return
        if _is_asset_visual_material_cfg(obj):
            reasons.append(f"{here}: VisualMaterialCfg asset")
            seen.add(ident)
            return
        if _is_visual_material_asset(obj):
            reasons.append(f"{here}: VisualMaterial asset")
            seen.add(ident)
            return
        if _is_visual_material_batch(obj):
            reasons.append(f"{here}: VisualMaterialBatch")
            seen.add(ident)
            return
        if _is_randomize_visual_material(obj):
            reasons.append(f"{here}: randomize_visual_material")
            seen.add(ident)
            return
        if isinstance(obj, str):
            compact = obj.replace(" ", "")
            if "randomize_visual_material" in obj:
                reasons.append(f"{here}: randomize_visual_material")
            elif "visual_material:VisualMaterial" in compact:
                reasons.append(f"{here}: VisualMaterial class_type {obj}")
            return
        module = getattr(type(obj), "__module__", "") or ""
        if _module_is_skipped(module):
            return
        if isinstance(obj, type) or module == "builtins":
            return
        seen.add(ident)
        if _looks_like_render_context(obj):
            materials = getattr(obj, "_visual_materials", None) or []
            batches = getattr(obj, "_visual_material_batches", None) or ()
            if materials:
                reasons.append(f"{here}: registered VisualMaterial assets ({len(list(materials))})")
            if batches:
                reasons.append(f"{here}: VisualMaterialBatch present ({len(list(batches))})")
        if isinstance(obj, dict):
            for key, value in obj.items():
                walk(value, f"{here}.{key}", depth + 1)
            return
        if isinstance(obj, (list, tuple, set)):
            for index, value in enumerate(obj):
                walk(value, f"{here}[{index}]", depth + 1)
            return
        for name, value in _child_attrs(obj):
            walk(value, f"{here}.{name}", depth + 1)

    walk(root, path, 0)
    return reasons


def reject_visual_material_usage(*roots: object, entry: str) -> None:
    """Fail-closed when VisualMaterial is visible but no O3DE writer can serve it.

    Static spawner PreviewSurfaceCfg / MdlFileCfg (sim.spawners.materials) are
    not rejected: official Cartpole meshes use those. After PTC-60, finalize
    skips this refusal when every O3DE consumer exposes visual_material_writer;
    the writer itself fails closed on unsupported channels or unresolved paths.
    """
    reasons: list[str] = []
    for index, root in enumerate(roots):
        reasons.extend(collect_visual_material_reasons(root, path=f"$[{index}]"))
    if reasons:
        raise ValueError(
            "VisualMaterial requires an O3DE visual_material_writer "
            f"({entry}): {'; '.join(reasons)}. "
            "refusing to start rather than silently skip writes."
        )


def _consumer_is_o3de_renderer(consumer: object) -> bool:
    if consumer is None:
        return False
    if type(consumer).__name__ == "O3DERenderer":
        return True
    try:
        from isaaclab_o3de.renderers.o3de_renderer import O3DERenderer
    except ImportError:
        return False
    return isinstance(consumer, O3DERenderer)


def _install_o3de_visual_material_finalize_hook() -> None:
    """Fail at RenderContext.finalize_consumers when an O3DE renderer is present.

    Official default-backend paths (no O3DERenderer in the consumer list) are
    unchanged, including the writer=None silent skip. Phase 1 must not rely on
    that skip when the resolved renderer is O3DE.
    """
    try:
        from isaaclab.renderers.render_context import RenderContext
    except ImportError:
        return
    original = RenderContext.finalize_consumers
    if getattr(original, "_o3de_m05_wrapped", False):
        return

    def finalize_consumers(self, visualizers, *, rebuild: bool = False):
        consumers = list(visualizers or ())
        entries = getattr(self, "_renderer_entries", ())
        try:
            consumers.extend(renderer for _cfg, renderer in entries)
        except Exception:  # noqa: BLE001
            pass
        o3de_consumers = [c for c in consumers if _consumer_is_o3de_renderer(c)]
        if o3de_consumers:
            # PTC-60: allow finalize when every O3DE consumer exposes a writer factory.
            if any(getattr(c, "visual_material_writer", None) is None for c in o3de_consumers):
                reject_visual_material_usage(self, *consumers, entry="finalize_consumers")
        return original(self, visualizers, rebuild=rebuild)

    finalize_consumers._o3de_m05_wrapped = True  # type: ignore[attr-defined]
    RenderContext.finalize_consumers = finalize_consumers  # type: ignore[method-assign]



@configclass
class O3DERendererCfg(RendererCfg):
    """Renderer configuration for the in-process O3DE RTX-standard backend.

    Declares the layouts actually delivered: ``rgb`` / ``rgba`` (Phase 1),
    ``depth`` / ``distance_to_image_plane`` (Phase 1b / R13), ``rgb_hdr``
    (R16, 3ch float32), and ``distance_to_camera`` (Phase 2 follow-up / A.2,
    1ch float32), ``motion_vectors`` (2ch float32; PTC-70 motion-order fix),
    ``albedo`` (4ch uint8), and camera/scene ``normals``
    (3ch float32 after R10G10B10A2 unpack).
    ``num_envs>1`` is rendered
    by a single offscreen View posed and read back once per environment
    (R14); this is not a tiled render product and is not claimed equivalent
    to Isaac RTX tiled rendering. This configuration must remain importable
    without Kit / ``isaacsim``.
    """

    class_type: type | str = "{DIR}.o3de_renderer:O3DERenderer"
    """Renderer implementation class (not implemented in R09)."""

    renderer_type: str = "o3de"
    """Type identifier for the O3DE renderer preset."""

    launcher_type: ClassVar[str | None] = None
    """O3DE does not launch Kit / Isaac Sim; the Native Host is attached via context."""

    cloning_contexts: tuple[type | str, ...] = ()
    """Phase 1 does not introduce an OVRTX/Fabric-style cloner."""

    engine_path: str | None = None
    """O3DE engine root. Empty means reuse an already-open context session."""

    project_path: str | None = None
    """O3DE project root. Empty means reuse an already-open context session."""

    project_build_path: str = "build/windows"
    """Build directory relative to :attr:`project_path`."""

    profile_bin_path: str | None = None
    """Optional explicit profile binary directory."""

    log_path: str | None = None
    """Optional host log path."""

    allow_create_host: bool = True
    """If True, the later renderer may Create a host when none is open. If False, attach only."""

    headless: bool = False
    """Default remains a windowed host.

    Appendix A.6 is only conditionally closed (R04: console-mode + DX12 is
    feasible). Windowless sessions must be process-isolated, and windowless
    ``Close`` is not a clean destructor. R17 keeps construction-time
    fail-closed for ``True`` and does not change this default.
    """

    offscreen_width: int | None = None
    """Offscreen view width. ``None`` uses ``CameraCfg.width``."""

    offscreen_height: int | None = None
    """Offscreen view height. ``None`` uses ``CameraCfg.height``."""

    depth_clipping_behavior: Literal["max", "zero", "none"] = "none"
    """Depth miss-pixel behavior, aligned with the RTX field name for CameraCfg forwarding."""

    colorize_semantic_segmentation: bool = True
    """When True, ``semantic_segmentation`` is 4ch uint8 using the official
    ``random_color_from_id`` palette. When False, it is 1ch int32 stable ids."""

    colorize_instance_segmentation: bool = True
    """When True, ``instance_segmentation`` is 4ch uint8 using the official
    ``random_color_from_id`` palette. When False, it is 1ch int32 stable ids."""

    colorize_instance_id_segmentation: bool = True
    """Kept fail-closed: ``instance_id_segmentation_fast`` is not delivered."""

    semantic_filter: str | list[str] = "*:*"
    """Kept fail-closed at the Phase 1 default; a non-default filter was not live-verified."""

    semantic_segmentation_mapping: dict = field(default_factory=dict)
    """Kept fail-closed empty. Colors come from the official palette, not this mapping."""

    async_rendering: bool = False
    """Phase 1 is synchronous. ``True`` is construction-time fail-closed."""

    readback_timeout_ticks: int = 120
    """Maximum NativeHost.Tick pumps while waiting for an offscreen readback."""

    fail_closed: bool = True
    """Timeouts, format mismatches, and host faults must raise. This cannot be disabled."""

    frame_transport: Literal["dx12_gpu_copy", "cpu_readback", "vulkan_gpu_copy"] = "dx12_gpu_copy"
    """Product default transport: DirectX 12 GPU copy (blit + shared-handle CUDA import).

    ``dx12_gpu_copy`` is the product default and prefers the DX12 shared-export
    path, falling back to CPU readback when that path is unavailable or fails.
    ``cpu_readback`` forces the CPU path. ``vulkan_gpu_copy`` is an explicit
    opt-in Vulkan GPU copy (also a GPU blit + shared-handle import, not zero-copy)
    and is not the product default. ``zero_copy`` remains rejected.
    """

    offscreen_pipeline_template: str = "IsaacLabOffscreenRT"
    """Product offscreen root pass template.

    Must be ``IsaacLabOffscreenRT`` so the root Output is an imported AttachmentImage
    (required by the DX12 shared-export path). Empty / other values that fall back
    to ``MainPipelineRenderToTexture`` leave a transient Output and make the GPU
    path unavailable (CPU readback fallback).
    """

    experimental_nvidia_dx12_cuda: bool = True
    """DX12 shared-handle CUDA import path (product default; historical name kept).

    Default True matches ``frame_transport="dx12_gpu_copy"``. Construction syncs
    this flag to ``frame_transport`` so the two knobs cannot disagree: CPU force
    sets it False; GPU default sets it True. This path still performs a GPU-side
    blit, does not deliver attachment-resident zero-copy, and does not close
    appendix A.11. On create / submit / export / import failure the renderer falls
    back to CPU readback and records that in the ledger; it must not claim GPU
    success with CPU pixels.
    """

    max_vram_mb: int = 16384
    """Appendix A.18 VRAM / resource cap in mebibytes.

    Exceeding the cap is fail-closed (``O3DERendererError``). The renderer
    must not lower the requested offscreen or camera resolution to stay
    under budget. This is a hard upper bound, not a reservation, and does
    not claim tiled-product cost equivalence with Isaac RTX.
    """

    multi_env_strategy: Literal["serial_single_view", "tiled"] = "serial_single_view"
    """How multiple Camera instances are rendered.

    Default ``serial_single_view`` keeps one offscreen View posed and read
    back once per environment. ``tiled`` places N env cameras into one atlas
    and splits to ``(N, H, W, C)`` in Python (currently ``rgb`` / ``rgba`` /
    ``depth`` / ``distance_to_image_plane`` / ``distance_to_camera`` /
    ``semantic_segmentation`` / ``instance_segmentation`` / ``rgb_hdr`` /
    ``motion_vectors`` / ``albedo`` / ``normals``; ``depth`` /
    ``distance_to_image_plane`` share one ``DepthLinear`` atlas,
    ``distance_to_camera`` is the same atlas converted per tile with local
    pixel coordinates, both segmentation kinds split the ``IdOutput`` atlas
    by integer pixel copy with no id interpolation, ``rgb_hdr`` splits
    ``DisplayMapperPass.Input``, ``motion_vectors`` splits
    ``MotionVectorPass.MotionVectorOutput`` with per-tile previous
    view-projection and motion-first submit order, ``albedo`` splits
    ``OpaquePass.Forward.AlbedoOutput`` to 4ch uint8 by row-major integer
    slice only, and ``normals`` is the camera-attached normals AOV—not a
    material normal map or mesh vertex normals—decoding the resolved 1x
    ``R10G10B10A2_UNORM`` signed-octahedron atlas per pixel to 3ch float32
    and splitting by row-major slice only). Other values are
    rejected. Tiled is not claimed equivalent to Isaac RTX tiled rendering.
    """

    multisample_samples: Literal[1, 2, 4, 8] = 1
    """Atom application-level MSAA sample count (window + offscreen).

    Default ``1`` (Cloud 2026-12-09). Allowed ``1/2/4/8``. Applied through
    ``RPISystem::SetApplicationMultisampleState`` so the NoMSAA/MSAA
    supervariant and every scene pipeline stay consistent. This is an
    Atom application-level switch: the window MainRenderPipeline follows
    the same sample count as the offscreen pipeline.
    """

    def __post_init__(self) -> None:
        super_post = getattr(super(), "__post_init__", None)
        if callable(super_post):
            super_post()
        self._validate_phase1_cfg_fields()

    def validate_config(self) -> None:
        """Re-check construction-time field constraints (hook used by ``isaaclab.utils.validate``)."""
        self._validate_phase1_cfg_fields()

    def supported_output_types(self) -> dict[RenderBufferKind, RenderBufferSpec]:
        """Return the layouts this renderer can actually deliver.

        Phase 1 delivered ``rgb`` / ``rgba``. Phase 1b adds ``depth`` and
        ``distance_to_image_plane`` (same buffer, two aliases; 1ch float32).
        R16 adds ``rgb_hdr`` (3ch float32, pre-tonemap DisplayMapper Input).
        Phase 2 follow-up adds ``distance_to_camera`` (1ch float32) after the
        Atom pixel formula closed (appendix A.2). That alias is on the
        support surface and was unconditionally accepted by Cloud on
        2026-11-30 against the existing e2e5 official read_output evidence;
        this wording update is not a new close. R18 adds ``semantic_segmentation`` and
        ``instance_segmentation`` (colorize on: 4ch uint8; off: 1ch int32).
        PTC-70 adds ``motion_vectors`` (2ch float32; submit before other AOV Tick),
        ``albedo`` (4ch uint8 from ``AlbedoOutput``), and camera/scene
        ``normals`` (3ch float32 after octahedron decode of ``NormalOutput``).
        ``instance_id_segmentation_fast``, and other undeclared AOVs must not
        appear here so :meth:`CameraCfg.validate_config` rejects them at
        construction time.
        """

        def segmentation_spec(colorize: bool) -> RenderBufferSpec:
            return RenderBufferSpec(4, wp.uint8) if colorize else RenderBufferSpec(1, wp.int32)

        return {
            RenderBufferKind.RGB: RenderBufferSpec(3, wp.uint8),
            RenderBufferKind.RGBA: RenderBufferSpec(4, wp.uint8),
            RenderBufferKind.DEPTH: RenderBufferSpec(1, wp.float32),
            RenderBufferKind.DISTANCE_TO_IMAGE_PLANE: RenderBufferSpec(1, wp.float32),
            RenderBufferKind.DISTANCE_TO_CAMERA: RenderBufferSpec(1, wp.float32),
            RenderBufferKind.RGB_HDR: RenderBufferSpec(3, wp.float32),
            RenderBufferKind.SEMANTIC_SEGMENTATION: segmentation_spec(self.colorize_semantic_segmentation),
            RenderBufferKind.INSTANCE_SEGMENTATION: segmentation_spec(self.colorize_instance_segmentation),
            RenderBufferKind.MOTION_VECTORS: RenderBufferSpec(2, wp.float32),
            RenderBufferKind.ALBEDO: RenderBufferSpec(4, wp.uint8),
            RenderBufferKind.NORMALS: RenderBufferSpec(3, wp.float32),
        }

    def validate_camera_cfg(self, camera_cfg: object) -> None:
        """Fail-closed on CameraCfg fields that Phase 1 cannot honor."""
        renderer_cfg = getattr(camera_cfg, "renderer_cfg", None)
        assert_resolved_o3de_renderer_cfg(renderer_cfg)

        isp_cfg = getattr(camera_cfg, "isp_cfg", None)
        if isp_cfg is not None:
            raise ValueError(
                "CameraCfg.isp_cfg is not supported by O3DERendererCfg in Phase 1; refusing to start."
            )

        reject_simple_shading_data_types(getattr(camera_cfg, "data_types", None))

        render_settings = getattr(camera_cfg, "render_settings", None)
        if render_settings:
            raise ValueError(
                "CameraCfg.render_settings is not empty; O3DERendererCfg does not forward "
                "OVRTX render-product attributes and refuses to start."
            )

        cloning_contexts = getattr(camera_cfg, "cloning_contexts", ()) or ()
        if cloning_contexts:
            raise ValueError(
                "CameraCfg.cloning_contexts is not supported by O3DERendererCfg in Phase 1; "
                "refusing to start."
            )

        spawn = getattr(camera_cfg, "spawn", None)
        if spawn is not None:
            if _is_fisheye_spawn(spawn):
                raise ValueError(
                    "FisheyeCameraCfg is not supported by O3DERendererCfg in Phase 1; refusing to start."
                )
            if _distortion_is_requested(getattr(spawn, "distortion", None)):
                raise ValueError(
                    "Non-zero or requested lens distortion is not supported by O3DERendererCfg "
                    "in Phase 1; refusing to start."
                )
            for attr_name in ("horizontal_aperture_offset", "vertical_aperture_offset"):
                value = getattr(spawn, attr_name, 0.0) or 0.0
                if abs(float(value)) > _APERTURE_OFFSET_EPS:
                    raise ValueError(
                        f"CameraCfg.spawn.{attr_name}={value} is not supported by O3DERendererCfg "
                        f"(absolute offset > {_APERTURE_OFFSET_EPS} is fail-closed)."
                    )
            f_stop = getattr(spawn, "f_stop", 0.0) or 0.0
            if float(f_stop) != 0.0:
                raise ValueError(
                    "CameraCfg.spawn.f_stop != 0 is not supported by O3DERendererCfg in Phase 1; "
                    "refusing to start."
                )

        self._validate_phase1_cfg_fields()

    def _segmentation_kinds_declared(self) -> bool:
        supported = {str(kind) for kind in self.supported_output_types()}
        return bool(supported & _SEGMENTATION_KINDS)

    def _validate_phase1_cfg_fields(self) -> None:
        if self.async_rendering:
            raise ValueError("O3DERendererCfg.async_rendering=True is not supported; refusing to start.")
        if self.multisample_samples not in (1, 2, 4, 8):
            raise ValueError(
                "O3DERendererCfg.multisample_samples must be 1, 2, 4, or 8; "
                f"got {self.multisample_samples!r}"
            )
        if self.frame_transport not in ("dx12_gpu_copy", "cpu_readback", "vulkan_gpu_copy"):
            raise ValueError(
                "O3DERendererCfg.frame_transport must be 'dx12_gpu_copy', "
                "'cpu_readback', or 'vulkan_gpu_copy'; "
                "zero_copy and other values are not supported."
            )
        # Keep the historical experimental switch aligned with DX12 GPU transport only.
        if self.frame_transport == "dx12_gpu_copy":
            self.experimental_nvidia_dx12_cuda = True
        else:
            self.experimental_nvidia_dx12_cuda = False
        if self.headless:
            raise ValueError(
                "O3DERendererCfg.headless=True remains fail-closed in Phase 1. "
                "Windowless capture is feasible (console-mode + DX12) but must be "
                "process-isolated; windowless Close is not a clean destructor."
            )
        if not self.fail_closed:
            raise ValueError("O3DERendererCfg.fail_closed must remain True.")
        if not isinstance(self.readback_timeout_ticks, int) or self.readback_timeout_ticks <= 0:
            raise ValueError(
                "O3DERendererCfg.readback_timeout_ticks must be a positive integer; refusing to start."
            )
        if self.depth_clipping_behavior not in ("none", "zero", "max"):
            raise ValueError(
                "O3DERendererCfg.depth_clipping_behavior must be one of "
                f"'none', 'zero', 'max'; got {self.depth_clipping_behavior!r}."
            )
        if self.cloning_contexts:
            raise ValueError(
                "O3DERendererCfg.cloning_contexts must remain empty in Phase 1; refusing to start."
            )
        if not isinstance(self.max_vram_mb, int) or isinstance(self.max_vram_mb, bool) or self.max_vram_mb <= 0:
            raise ValueError(
                "O3DERendererCfg.max_vram_mb must be a positive integer (MiB); refusing to start."
            )
        if self.multi_env_strategy not in ("serial_single_view", "tiled"):
            raise ValueError(
                "O3DERendererCfg.multi_env_strategy must be 'serial_single_view' or 'tiled'; "
                f"got {self.multi_env_strategy!r}."
            )
        # R18 delivers semantic/instance colorize flags. Unverified segmentation
        # fields stay fail-closed even after those kinds are declared.
        if self.semantic_filter != _SEGMENTATION_FIELD_DEFAULTS["semantic_filter"]:
            raise ValueError(
                f"O3DERendererCfg.semantic_filter={self.semantic_filter!r} is not the delivered "
                "default and was not live-verified; refusing to start."
            )
        if self.semantic_segmentation_mapping != _SEGMENTATION_FIELD_DEFAULTS["semantic_segmentation_mapping"]:
            raise ValueError(
                "O3DERendererCfg.semantic_segmentation_mapping is not empty; colors come from "
                "the official random_color_from_id palette, not this mapping. Refusing to start."
            )
        if self.colorize_instance_id_segmentation != _SEGMENTATION_FIELD_DEFAULTS["colorize_instance_id_segmentation"]:
            raise ValueError(
                "O3DERendererCfg.colorize_instance_id_segmentation is not delivered; "
                "instance_id_segmentation_fast is not in supported_output_types(); refusing to start."
            )


def _install_camera_cfg_validation_hook() -> None:
    """Extend official CameraCfg.validate_config for resolved O3DERendererCfg only.

    Official data-type wording stays in CameraCfg.validate_config (HEAD ``:263``). Extra
    O3DE spawn / ISP / render_settings checks run only when the resolved renderer is
    O3DERendererCfg, so unrequested default-backend paths are unchanged.
    """
    try:
        from isaaclab.sensors.camera.camera_cfg import CameraCfg
    except ImportError:
        return
    original = CameraCfg.validate_config
    if getattr(original, "_o3de_r09_wrapped", False):
        return

    def validate_config(self) -> None:
        original(self)
        renderer_cfg = getattr(self, "renderer_cfg", None)
        if isinstance(renderer_cfg, O3DERendererCfg):
            renderer_cfg.validate_camera_cfg(self)

    validate_config._o3de_r09_wrapped = True  # type: ignore[attr-defined]
    CameraCfg.validate_config = validate_config  # type: ignore[method-assign]


_install_camera_cfg_validation_hook()
_install_o3de_visual_material_finalize_hook()
