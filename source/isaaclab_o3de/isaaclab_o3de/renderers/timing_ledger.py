# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""R17 / PTC-43 timing-ledger helpers.

These records are wall-clock measurements around Python / Native Host API
calls. They are not GPU timestamps. Viewer CPU observation spans (pose
copy timing) must not be written here or interpreted as image zero-copy.
"""

from __future__ import annotations

from typing import Any

FRAME_TRANSPORT_CPU_READBACK = "cpu_readback"
FRAME_TRANSPORT_DX12_GPU_COPY = "dx12_gpu_copy"
FRAME_TRANSPORT_VULKAN_GPU_COPY = "vulkan_gpu_copy"

GPU_UNMEASURED_REASON = (
    "Native Host does not expose GPU timestamps this round; R17 is Python-only "
    "and does not rebuild isaaclab_o3de_native.pyd. Wall-clock Tick / copy "
    "spans are not GPU time."
)

VIEWER_SPAN_NOTE = (
    "Viewer CPU observation spans (pose-copy timing) are not part of this "
    "ledger and are not interpreted as image zero-copy or GPU time."
)

TICK_SOURCE = (
    "time.perf_counter around each context.tick() call in the offscreen "
    "readback wait loop (Python wrapper inclusive; not a GPU timestamp)"
)

TICK_NATIVE_SOURCE = (
    "time.perf_counter around native_module().tick() inside O3DENativeContext.tick(); "
    "unavailable when the injected context has no such hook (e.g. kitless FakeNativeContext)"
)

READBACK_WAIT_SOURCE = (
    "time.perf_counter from the start of the wait loop until poll returns a "
    "completed descriptor; includes Tick + poll, excludes the later CPU staging copy. "
    "tick_wall_s is a subset of this span and must not be added to it."
)

CPU_COPY_SOURCE = (
    "time.perf_counter around copy / copy_offscreen_readback plus unpack into "
    "the renderer CPU staging buffer"
)

DEVICE_COPY_SOURCE = (
    "time.perf_counter around the explicit CPU staging -> camera_data / "
    "spec.device copy in read_output. Even when spec.device is cuda:0 this is "
    "a CPU bounce, not zero-copy."
)


def measured_span(wall_s: float, source: str, **extra: Any) -> dict[str, Any]:
    """Return a measured wall-clock span record."""
    record = {
        "measured": True,
        "status": "measured",
        "wall_s": float(wall_s),
        "source": source,
        "reason": None,
    }
    record.update(extra)
    return record


def unmeasured_span(reason: str, *, source: str | None = None, **extra: Any) -> dict[str, Any]:
    """Return an explicit unmeasured / unavailable span. wall_s is always null."""
    record = {
        "measured": False,
        "status": "unmeasured",
        "wall_s": None,
        "source": source,
        "reason": reason,
    }
    record.update(extra)
    return record


def gpu_unmeasured() -> dict[str, Any]:
    return unmeasured_span(GPU_UNMEASURED_REASON)


def make_capture_ledger(
    *,
    capture_id: int,
    view_id: int,
    env_idx: int,
    submit_kind: str | None,
    tick_count: int,
    tick_wall_s: float,
    readback_wait_wall_s: float,
    cpu_copy_wall_s: float,
    tick_native_wall_s: float | None = None,
    frame_transport: str = FRAME_TRANSPORT_CPU_READBACK,
) -> dict[str, Any]:
    """Build a per-submit / per-AOV ledger. Device copy is filled later."""
    tick_native = (
        measured_span(tick_native_wall_s, TICK_NATIVE_SOURCE)
        if tick_native_wall_s is not None
        else unmeasured_span(
            "injected or fake context does not expose native_module().tick() wall time",
            source=TICK_NATIVE_SOURCE,
        )
    )
    return {
        "capture_id": int(capture_id),
        "view_id": int(view_id),
        "env_idx": int(env_idx),
        "submit_kind": submit_kind,
        "tick_count": int(tick_count),
        "tick": measured_span(tick_wall_s, TICK_SOURCE, count=int(tick_count)),
        "tick_native": tick_native,
        "readback_wait": measured_span(readback_wait_wall_s, READBACK_WAIT_SOURCE),
        "cpu_copy": measured_span(cpu_copy_wall_s, CPU_COPY_SOURCE),
        "device_copy": unmeasured_span(
            "device copy is recorded in read_output after all per-AOV CPU staging finishes",
            source=DEVICE_COPY_SOURCE,
        ),
        "gpu_time": gpu_unmeasured(),
        "frame_transport": str(frame_transport),
        "zero_copy": False,
        "viewer_observation_spans_used": False,
        "notes": [
            VIEWER_SPAN_NOTE,
            "tick_wall_s is a subset of readback_wait_wall_s; do not sum them.",
        ],
    }


def finalize_frame_ledger(
    captures: list[dict[str, Any]],
    *,
    device_copy_wall_s: float,
    kinds: tuple[str, ...] | list[str],
    width: int,
    height: int,
    device: str,
    frame_transport: str | None = None,
) -> dict[str, Any]:
    """Aggregate per-AOV ledgers and attach the measured device-copy span."""
    tick_count = sum(int(item.get("tick_count") or 0) for item in captures)
    tick_wall = sum(float(item["tick"]["wall_s"]) for item in captures if item.get("tick", {}).get("measured"))
    wait_wall = sum(
        float(item["readback_wait"]["wall_s"])
        for item in captures
        if item.get("readback_wait", {}).get("measured")
    )
    cpu_wall = sum(
        float(item["cpu_copy"]["wall_s"]) for item in captures if item.get("cpu_copy", {}).get("measured")
    )
    native_vals = [
        float(item["tick_native"]["wall_s"])
        for item in captures
        if item.get("tick_native", {}).get("measured") and item["tick_native"].get("wall_s") is not None
    ]
    tick_native = (
        measured_span(sum(native_vals), TICK_NATIVE_SOURCE)
        if native_vals
        else unmeasured_span(
            "injected or fake context does not expose native_module().tick() wall time",
            source=TICK_NATIVE_SOURCE,
        )
    )
    finalized_captures = []
    for item in captures:
        copied = dict(item)
        copied["device_copy"] = measured_span(device_copy_wall_s, DEVICE_COPY_SOURCE)
        finalized_captures.append(copied)
    if frame_transport is None:
        transports = {
            str(item.get("frame_transport") or FRAME_TRANSPORT_CPU_READBACK) for item in finalized_captures
        }
        if len(transports) == 1:
            resolved_transport = next(iter(transports))
        elif FRAME_TRANSPORT_DX12_GPU_COPY in transports and FRAME_TRANSPORT_CPU_READBACK in transports:
            # Mixed captures in one frame: report CPU because GPU-only claim would be false.
            resolved_transport = FRAME_TRANSPORT_CPU_READBACK
        else:
            resolved_transport = FRAME_TRANSPORT_CPU_READBACK
    else:
        resolved_transport = str(frame_transport)
    return {
        "kinds": list(kinds),
        "width": int(width),
        "height": int(height),
        "spec_device": str(device),
        "capture_count": len(finalized_captures),
        "captures": finalized_captures,
        "tick_count": int(tick_count),
        "tick": measured_span(tick_wall, TICK_SOURCE, count=int(tick_count)),
        "tick_native": tick_native,
        "readback_wait": measured_span(wait_wall, READBACK_WAIT_SOURCE),
        "cpu_copy": measured_span(cpu_wall, CPU_COPY_SOURCE),
        "device_copy": measured_span(device_copy_wall_s, DEVICE_COPY_SOURCE),
        "gpu_time": gpu_unmeasured(),
        "frame_transport": resolved_transport,
        "zero_copy": False,
        "viewer_observation_spans_used": False,
        "notes": [
            VIEWER_SPAN_NOTE,
            "tick_wall_s is a subset of readback_wait_wall_s; do not sum them.",
            "Serial AOV / env waits are summed; they ran one after another on the same Host.",
            f"device_copy destination is spec.device={device!r} after a CPU bounce; not zero-copy.",
        ],
    }
