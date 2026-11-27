"""R07 / PTC-34 author-side probe: complete O3DENativeContext refcount and topologies.

Covers the Phase 1 author-side gates:

1. A later holder reuses the existing Context / Host and never calls
   NativeHost.Create a second time.
2. A second load with a different scene descriptor is fail-closed.
3. One Lab physics step allows at most one pose submit + one offscreen submit.
4. allow_create_host=False with no Host present fails immediately (no Create).
5. Both arrival orders (Visualizer then Renderer, Renderer then Visualizer)
   share a single Host and do not overwrite scene_generation with a second Load.

Viewport holders are test fixtures that simulate NativeO3DEVisualizer
acquire/release. This file does not modify native_visualizer.py (R08).

Tests only call tick() / tick_if_idle() (never env.step / sim.step). The
window is not used as an observation source. N02 resource-release gap remains
OPEN. Same-process Close() then Create()/acquire() is forbidden; multi-session
cases run in a fresh process. Default path is windowed (no headless=True).
"""

from __future__ import annotations

import array
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Make the isaaclab_o3de package importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaaclab_o3de.native import PROFILE_BIN  # noqa: E402
from isaaclab_o3de.native_context import (  # noqa: E402
    ContextHolderKind,
    ContextState,
    ContextTopology,
    NativeContextError,
    NativeContextFailedError,
    O3DENativeContext,
)
from test_r01_offscreen_readback import (  # noqa: E402
    AOV_COLOR,
    ENGINE,
    OFFSCREEN_HEIGHT,
    OFFSCREEN_WIDTH,
    PROJECT,
    _log,
    _wait_for_rtt_compiled,
)
from test_r02_camera_pose_cartpole import _cartpole_descriptor  # noqa: E402

EVIDENCE = Path(r"C:\Users\cloud.jin\Workspace\tmp\r07_native_context_complete_20261126")
VIEW_ID = 1
STARTUP_TICKS = 60
READBACK_TICK_BUDGET = 120
PYTHON312 = Path(
    r"C:\Users\cloud.jin\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\python.exe"
)
# Per-subprocess wall clock. No retry loop: a timeout or crash stops the run.
CASE_TIMEOUT_SEC = 900


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _python() -> str:
    return str(PYTHON312 if PYTHON312.is_file() else sys.executable)


def _host_kwargs(log_path: Path) -> dict[str, Any]:
    return {
        "engine_path": ENGINE,
        "project_path": PROJECT,
        "profile_bin_path": PROFILE_BIN,
        "log_path": str(log_path.parent / "o3de_logs"),
    }


def _empty_pose_kwargs(frame_id: int) -> dict[str, Any]:
    """Empty pose batch using N02/R02 array.array + memoryview C-contiguous buffers.

    memoryview.cast() cannot invent a zero-length axis, so empty 2-D positions /
    quaternions are a zero-row slice of a one-row R02-style view. ids is an
    empty 1-D signed 64-bit view over array.array("q").
    """
    ids = memoryview(array.array("q"))
    positions = memoryview(array.array("f", (0.0, 0.0, 0.0)).tobytes()).cast("f", (1, 3))[:0]
    quaternions = memoryview(array.array("f", (0.0, 0.0, 0.0, 1.0)).tobytes()).cast("f", (1, 4))[:0]
    return {
        "frame_id": int(frame_id),
        "ids": ids,
        "positions": positions,
        "quaternions": quaternions,
    }


class _VisualizerFixture:
    """Stand-in for NativeO3DEVisualizer.acquire/release (R08 not started)."""

    def __init__(self, log_path: Path, *, allow_create_host: bool = True) -> None:
        self.lease = O3DENativeContext.acquire_lease(
            holder=ContextHolderKind.VISUALIZER,
            allow_create_host=allow_create_host,
            **_host_kwargs(log_path),
        )
        self.context = self.lease.context

    def close(self) -> None:
        self.lease.close()


class _RendererFixture:
    """Stand-in for O3DERenderer.acquire/release (R10 not started)."""

    def __init__(self, log_path: Path, *, allow_create_host: bool = True) -> None:
        self.lease = O3DENativeContext.acquire_lease(
            holder=ContextHolderKind.RENDERER,
            allow_create_host=allow_create_host,
            **_host_kwargs(log_path),
        )
        self.context = self.lease.context

    def close(self) -> None:
        self.lease.close()


def _startup_ticks(ctx: O3DENativeContext, log_path: Path) -> None:
    ticks_before = int(ctx.native_module().tick_count())
    for _ in range(STARTUP_TICKS):
        ctx.tick()
    _log(
        log_path,
        f"startup ticks_before={ticks_before} tick_count={ctx.native_module().tick_count()} "
        f"scene_ready={ctx.native_module().scene_ready()} state={ctx.state.value} "
        f"window={int(ctx.native_module().window_handle() or 0):#x}",
    )
    if int(ctx.native_module().tick_count()) < 1:
        raise RuntimeError("Tick did not advance")


def _prepare_offscreen(ctx: O3DENativeContext, log_path: Path) -> dict[str, Any]:
    ctx.create_offscreen_view(VIEW_ID, OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT)
    _log(log_path, f"created offscreen view {VIEW_ID} at {OFFSCREEN_WIDTH}x{OFFSCREEN_HEIGHT}")
    return _wait_for_rtt_compiled(ctx.native_module(), log_path)


def _wrap_native_create(ctx: O3DENativeContext) -> list[int]:
    native = ctx.native_module()
    calls: list[int] = []
    original = native.create

    def _guarded(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    native.create = _guarded  # type: ignore[method-assign]
    return calls


def _assert_single_host(ctx: O3DENativeContext) -> dict[str, Any]:
    native = ctx.native_module()
    if not native.is_open():
        raise RuntimeError("host is not open")
    host_pid = int(native.pid())
    if host_pid != os.getpid():
        raise RuntimeError(f"host pid {host_pid} != python pid {os.getpid()}")
    return {"host_pid": host_pid, "python_pid": os.getpid(), "is_open": True}


def test_allow_create_host_false_no_host(log_path: Path) -> dict[str, Any]:
    """Gate 4: allow_create_host=False and no Host present must fail immediately."""
    _log(log_path, "allow_create_host=False with no Host")
    inst_before = O3DENativeContext.instance()
    if inst_before is not None and inst_before.state not in (
        ContextState.UNINITIALIZED,
        ContextState.CLOSED,
    ):
        raise RuntimeError(f"unexpected pre-existing context state={inst_before.state.value}")

    from isaaclab_o3de.native import load_native

    native = load_native()
    if native.is_open():
        raise RuntimeError("Host already open; this case must run in a fresh process")

    error = None
    try:
        O3DENativeContext.acquire(
            allow_create_host=False,
            holder=ContextHolderKind.RENDERER,
            **_host_kwargs(log_path),
        )
    except NativeContextError as exc:
        error = f"{type(exc).__name__}: {exc}"
    if error is None:
        raise RuntimeError("allow_create_host=False unexpectedly opened or attached a host")
    if "allow_create_host=False" not in error:
        raise RuntimeError(f"unexpected error: {error}")
    if native.is_open():
        raise RuntimeError("allow_create_host=False created a Host")
    inst_after = O3DENativeContext.instance()
    if inst_after is not None and inst_after.is_open():
        raise RuntimeError("context instance left a Host open")
    result = {
        "ok": True,
        "error": error,
        "host_open": bool(native.is_open()),
        "instance_present": inst_after is not None,
        "n02_resource_release_gap_open": True,
    }
    _log(log_path, "allow_create_host=False " + json.dumps(result, default=str))
    return result


def _acquire_in_order(
    log_path: Path, first: str
) -> tuple[_VisualizerFixture | _RendererFixture, _VisualizerFixture | _RendererFixture, str]:
    if first == "visualizer":
        viz = _VisualizerFixture(log_path, allow_create_host=True)
        rnd = _RendererFixture(log_path, allow_create_host=False)
        return viz, rnd, "visualizer_then_renderer"
    if first == "renderer":
        rnd = _RendererFixture(log_path, allow_create_host=True)
        viz = _VisualizerFixture(log_path, allow_create_host=False)
        return viz, rnd, "renderer_then_visualizer"
    raise RuntimeError(f"unknown first holder {first}")


def test_live_session(first: str, log_path: Path, evidence: Path, *, fail_mode: str) -> dict[str, Any]:
    """Shared live-host session for one arrival order.

    fail_mode:
      - descriptor: end with a mismatched second Load (fail-closed), then
        same-process acquire after close must be refused without Create.
      - step: end with a second pose / offscreen submit in the same guarded
        step (fail-closed).
    """
    _log(log_path, f"live session first={first} fail_mode={fail_mode}")
    result: dict[str, Any] = {
        "ok": False,
        "arrival": None,
        "fail_mode": fail_mode,
        "n02_resource_release_gap_open": True,
        "used_env_step": False,
        "used_sim_step": False,
        "used_request_frame_capture": False,
        "headless": False,
        "window_is_observation_source": False,
    }
    first_holder: _VisualizerFixture | _RendererFixture | None = None
    second_holder: _VisualizerFixture | _RendererFixture | None = None
    viz: _VisualizerFixture | None = None
    rnd: _RendererFixture | None = None
    ctx: O3DENativeContext | None = None
    try:
        if first == "visualizer":
            viz = _VisualizerFixture(log_path, allow_create_host=True)
            first_holder = viz
        else:
            rnd = _RendererFixture(log_path, allow_create_host=True)
            first_holder = rnd
        ctx = first_holder.context
        if not ctx.created_here:
            raise RuntimeError("first holder did not create the Host")
        if ctx.native_create_count != 1:
            raise RuntimeError(f"expected native_create_count=1, got {ctx.native_create_count}")
        if not ctx.is_open():
            raise RuntimeError("host did not open")
        if ctx.created_here and not ctx.native_module().level_requested():
            raise RuntimeError("LoadLevel isaaclabempty was not requested")
        result["host"] = _assert_single_host(ctx)
        result["created_here"] = ctx.created_here
        result["session_id"] = ctx.session_id
        result["initial_topology"] = ctx.topology.value
        result["initial_tick_owner"] = ctx.tick_owner.value if ctx.tick_owner else None

        # Create already requested IsaacLabEmpty; load_min_scene cannot be used
        # as a second LoadLevel. Map the Cartpole scene once via Context.
        _startup_ticks(ctx, log_path)
        create_calls = _wrap_native_create(ctx)
        descriptor = _cartpole_descriptor()
        load_before_first = ctx.native_load_count
        gen_after_first = ctx.load_mapped_scene(descriptor)
        if ctx.native_load_count != load_before_first + 1:
            raise RuntimeError("first load_mapped_scene did not call native Load")
        hash_after_first = ctx.scene_descriptor_hash
        _log(log_path, f"first load_mapped_scene generation={gen_after_first} hash={hash_after_first}")

        # Later holder reuses; allow_create_host=False must attach because Host exists.
        if first == "visualizer":
            rnd = _RendererFixture(log_path, allow_create_host=False)
            second_holder = rnd
        else:
            viz = _VisualizerFixture(log_path, allow_create_host=False)
            second_holder = viz
        if second_holder.context is not ctx:
            raise RuntimeError("second holder did not attach the existing context")
        if create_calls:
            raise RuntimeError(f"second acquire invoked NativeHost.Create: {create_calls}")
        if ctx.native_create_count != 1:
            raise RuntimeError(f"native_create_count changed after attach: {ctx.native_create_count}")
        if ctx.refcount != 2:
            raise RuntimeError(f"expected refcount=2 after second holder, got {ctx.refcount}")
        if ctx.topology is not ContextTopology.COEXISTENCE:
            raise RuntimeError(f"expected coexistence topology, got {ctx.topology}")
        if ctx.tick_owner is not ContextHolderKind.RENDERER:
            raise RuntimeError(f"expected tick_owner=renderer, got {ctx.tick_owner}")
        result["attach"] = {
            "ok": True,
            "same_instance": second_holder.context is ctx,
            "second_create_calls": len(create_calls),
            "native_create_count": ctx.native_create_count,
            "refcount": ctx.refcount,
            "topology": ctx.topology.value,
            "tick_owner": ctx.tick_owner.value,
            "holders": [h.value for h in ctx.holders],
        }
        _log(log_path, "attach " + json.dumps(result["attach"], default=str))

        # Same descriptor: must reuse generation and must not call Load again.
        gen_after_second = ctx.load_mapped_scene(descriptor)
        if gen_after_second != gen_after_first:
            raise RuntimeError(
                f"scene_generation overwritten: {gen_after_first} -> {gen_after_second}"
            )
        if ctx.native_load_count != load_before_first + 1:
            raise RuntimeError(
                f"second load_mapped_scene called native Load again: count={ctx.native_load_count}"
            )
        if int(ctx.native_module().scene_generation()) != int(gen_after_first):
            raise RuntimeError("native scene_generation changed after deduped load")
        result["scene_dedup"] = {
            "ok": True,
            "generation": gen_after_first,
            "generation_after_second": gen_after_second,
            "native_load_count": ctx.native_load_count,
            "descriptor_hash": ctx.scene_descriptor_hash,
        }
        _log(log_path, "scene_dedup " + json.dumps(result["scene_dedup"], default=str))

        result["arrival"] = (
            "visualizer_then_renderer" if first == "visualizer" else "renderer_then_visualizer"
        )
        result["host_after_attach"] = _assert_single_host(ctx)

        compiled = _prepare_offscreen(ctx, log_path)
        result["rtt_pipeline_ids"] = [p.get("id") for p in compiled.get("rtt_pipelines", [])]

        # Unique tick_owner: one guarded step, one pose + one offscreen, idle
        # pump must not Tick while pending and must not submit again after.
        step = ctx.begin_step()
        pose_receipt = ctx.update_transforms(**_empty_pose_kwargs(int(ctx.native_module().tick_count())))
        idle_before_submit = ctx.tick_if_idle()
        capture_id = ctx.submit(VIEW_ID, AOV_COLOR, {"session": ctx.session_id})
        idle_while_pending = ctx.tick_if_idle()
        if idle_while_pending:
            raise RuntimeError("tick_if_idle() pumped Tick while readback was pending")
        ticks_before_read = ctx.step_native_ticks
        data = ctx.read_output(capture_id, timeout_ticks=READBACK_TICK_BUDGET)
        if not isinstance(data, (bytes, bytearray)) or len(data) <= 0:
            raise RuntimeError("read_output did not return independent pixel bytes")
        # Window handle may be non-zero (Phase 1 still opens a window) but
        # observation came from offscreen copy, not a window capture.
        idle_after = ctx.tick_if_idle()
        if ctx.step_pose_submitted is not True or ctx.step_offscreen_submitted is not True:
            raise RuntimeError("step flags were not set after pose + offscreen submit")
        if ctx.native_load_count != load_before_first + 1:
            raise RuntimeError("step path triggered an extra scene Load")
        result["one_step_idle"] = {
            "ok": True,
            "step": step,
            "pose_receipt": pose_receipt,
            "idle_before_submit": bool(idle_before_submit),
            "idle_while_pending": bool(idle_while_pending),
            "idle_after_readback": bool(idle_after),
            "capture_id": capture_id,
            "byte_count": len(data),
            "step_native_ticks": ctx.step_native_ticks,
            "ticks_during_read_output": ctx.step_native_ticks - ticks_before_read,
            "step_display_ticks": ctx.step_display_ticks,
            "window_handle": int(ctx.native_module().window_handle() or 0),
        }
        _log(log_path, "one_step_idle " + json.dumps(result["one_step_idle"], default=str))

        # Releasing one holder must not Close the Host.
        first_holder.close()
        first_holder.close()  # idempotent lease close
        if not ctx.is_open():
            raise RuntimeError("host closed after the first holder released")
        if ctx.refcount != 1:
            raise RuntimeError(f"expected refcount=1 after first release, got {ctx.refcount}")
        result["partial_release"] = {
            "ok": True,
            "refcount": ctx.refcount,
            "is_open": ctx.is_open(),
            "topology": ctx.topology.value,
            "tick_owner": ctx.tick_owner.value if ctx.tick_owner else None,
        }

        if fail_mode == "descriptor":
            mismatch_error = None
            load_before = ctx.native_load_count
            gen_before = ctx.scene_generation
            try:
                ctx.load_mapped_scene('{"objects":[{"id":1,"path":"/r07/mismatch"}]}')
            except NativeContextFailedError as exc:
                mismatch_error = str(exc)
            if mismatch_error is None or ctx.state is not ContextState.FAILED:
                raise RuntimeError(
                    f"descriptor mismatch did not fail-closed (state={ctx.state.value}, error={mismatch_error})"
                )
            if "descriptor mismatch" not in mismatch_error:
                raise RuntimeError(f"FAILED reason was not a descriptor mismatch: {mismatch_error}")
            if ctx.native_load_count != load_before:
                raise RuntimeError("mismatched load called native Load")
            if ctx.scene_generation != gen_before:
                raise RuntimeError("scene_generation changed after rejected load")
            sticky_ok = True
            try:
                ctx.tick()
                sticky_ok = False
                raise RuntimeError("tick after descriptor mismatch returned instead of raising")
            except NativeContextFailedError:
                pass
            try:
                ctx.load_min_scene()
                sticky_ok = False
                raise RuntimeError("load_min_scene after mismatch returned instead of raising")
            except NativeContextFailedError:
                pass
            # Failure is sticky for every remaining holder (renderer and the
            # already-released visualizer fixture share the same context).
            try:
                second_holder.context.raise_if_failed()
                sticky_ok = False
                raise RuntimeError("remaining holder did not observe FAILED")
            except NativeContextFailedError:
                pass
            result["descriptor_mismatch"] = {
                "ok": True,
                "error": mismatch_error,
                "sticky": sticky_ok,
                "native_load_count": ctx.native_load_count,
                "generation": ctx.scene_generation,
                "state": ctx.state.value,
            }
            _log(log_path, "descriptor_mismatch " + json.dumps(result["descriptor_mismatch"], default=str))
        elif fail_mode == "step":
            step2 = ctx.begin_step()
            ctx.update_transforms(**_empty_pose_kwargs(int(ctx.native_module().tick_count())))
            ctx.submit(VIEW_ID, AOV_COLOR, {"session": ctx.session_id})
            pose_error = None
            try:
                ctx.update_transforms(**_empty_pose_kwargs(int(ctx.native_module().tick_count()) + 1))
            except NativeContextFailedError as exc:
                pose_error = str(exc)
            if pose_error is None or ctx.state is not ContextState.FAILED:
                raise RuntimeError(
                    f"second pose submit did not fail-closed (state={ctx.state.value}, error={pose_error})"
                )
            if "pose submit already performed" not in pose_error:
                raise RuntimeError(f"FAILED reason was not a pose-step violation: {pose_error}")
            sticky_ok = True
            try:
                ctx.submit(VIEW_ID, AOV_COLOR, {"session": ctx.session_id})
                sticky_ok = False
                raise RuntimeError("second offscreen submit after pose failure returned")
            except NativeContextFailedError:
                pass
            try:
                second_holder.context.tick_if_idle()
                sticky_ok = False
                raise RuntimeError("tick_if_idle after step failure returned")
            except NativeContextFailedError:
                pass
            result["step_fail_closed"] = {
                "ok": True,
                "step": step2,
                "error": pose_error,
                "sticky": sticky_ok,
                "state": ctx.state.value,
            }
            _log(log_path, "step_fail_closed " + json.dumps(result["step_fail_closed"], default=str))
        else:
            raise RuntimeError(f"unknown fail_mode {fail_mode}")

        # Remaining holder close + idempotent context close.
        second_holder.close()
        # After last lease release the host should already be closing/closed.
        # Force-close is still idempotent and legal from FAILED/CLOSED.
        ctx.close()
        ctx.close()
        result["double_close_safe"] = True
        result["state_after_close"] = ctx.state.value
        result["is_open_after_close"] = ctx.is_open()
        result["fail_reason_retained"] = ctx.fail_reason
        _log(log_path, f"closed state={ctx.state.value} fail_reason={ctx.fail_reason!r}")

        if fail_mode == "descriptor":
            # Same-process acquire after Close must be refused without Create.
            create_calls_after: list[int] = []
            if ctx.native_module() is not None:
                create_calls_after = _wrap_native_create(ctx)
            closed_error = None
            try:
                O3DENativeContext.acquire(
                    allow_create_host=True,
                    holder=ContextHolderKind.TEST,
                    **_host_kwargs(log_path),
                )
            except NativeContextError as exc:
                closed_error = f"{type(exc).__name__}: {exc}"
            if closed_error is None:
                raise RuntimeError("same-process acquire after close unexpectedly succeeded")
            if "0xC0000005" not in closed_error and "forbidden" not in closed_error.lower():
                raise RuntimeError(f"closed-session error was not the Close-then-Create guard: {closed_error}")
            if create_calls_after:
                raise RuntimeError("acquire after close invoked NativeHost.Create")
            result["close_then_acquire_forbidden"] = {
                "ok": True,
                "error": closed_error,
                "create_calls": len(create_calls_after),
                "process_survived": True,
            }
            _log(
                log_path,
                "close_then_acquire " + json.dumps(result["close_then_acquire_forbidden"], default=str),
            )

        result["ok"] = True
        result["n02_resource_release_gap_open"] = True
        return result
    except Exception:
        if ctx is not None:
            try:
                ctx.close()
            except Exception:
                pass
        raise
    finally:
        # Leases may already be released; close is idempotent.
        if viz is not None:
            try:
                viz.close()
            except Exception:
                pass
        if rnd is not None:
            try:
                rnd.close()
            except Exception:
                pass


def _run_case_subprocess(case: str, evidence: Path, log_path: Path) -> dict[str, Any]:
    env = os.environ.copy()
    env["ISAACLAB_R07_EVIDENCE"] = str(evidence)
    env["TEMP"] = r"C:\Users\cloud.jin\Workspace\tmp"
    env["TMP"] = r"C:\Users\cloud.jin\Workspace\tmp"
    cmd = [_python(), str(Path(__file__).resolve()), "--case", case]
    _log(log_path, f"subprocess start case={case} cmd={cmd}")
    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=CASE_TIMEOUT_SEC,
    )
    out_path = evidence / f"{case}_stdout.log"
    err_path = evidence / f"{case}_stderr.log"
    out_path.write_text(completed.stdout or "", encoding="utf-8")
    err_path.write_text(completed.stderr or "", encoding="utf-8")
    payload_path = evidence / f"{case}_result.json"
    payload: dict[str, Any] = {
        "ok": False,
        "exit": completed.returncode,
        "stdout_tail": (completed.stdout or "")[-2000:],
    }
    if payload_path.is_file():
        try:
            payload.update(json.loads(payload_path.read_text(encoding="utf-8")))
        except json.JSONDecodeError as exc:
            payload["json_error"] = str(exc)
    payload["exit"] = completed.returncode
    payload["ok"] = bool(payload.get("ok")) and completed.returncode == 0
    _log(log_path, f"subprocess end case={case} exit={completed.returncode} ok={payload.get('ok')}")
    if completed.returncode != 0 and completed.returncode != -1073741819:
        _log(log_path, f"subprocess stderr tail: {(completed.stderr or '')[-1500:]}")
    if completed.returncode == -1073741819:
        payload["crashed"] = True
        payload["crash"] = "0xC0000005"
        payload["ok"] = False
        _log(log_path, f"subprocess case={case} crashed with ACCESS_VIOLATION")
    return payload


def run_r07(evidence: Path = EVIDENCE) -> dict[str, Any]:
    evidence.mkdir(parents=True, exist_ok=True)
    log_path = evidence / "r07.log"
    if log_path.exists():
        log_path.unlink()
    _log(log_path, "R07 O3DENativeContext refcount + topologies probe start")
    _log(log_path, f"python={_python()} version={sys.version.replace(chr(10), ' ')}")
    _log(log_path, "N02 historical resource-release assertion gap remains OPEN")
    _log(log_path, "same-process Close() then Create() remains forbidden")

    result: dict[str, Any] = {
        "ok": False,
        "pid": os.getpid(),
        "used_env_step": False,
        "used_sim_step": False,
        "used_request_frame_capture": False,
        "n02_resource_release_gap_open": True,
        "phase1_complete": False,
        "phase0_unconditional": False,
        "pyd": str(PROJECT / "build" / "windows" / "bin" / "host_profile" / "isaaclab_o3de_native.pyd"),
    }
    # Sequential subprocesses only: never a second Atom Host in parallel.
    result["allow_create_host_false"] = _run_case_subprocess("allow_create_false", evidence, log_path)
    result["arrival_visualizer_then_renderer"] = _run_case_subprocess(
        "arrival_viz_then_renderer", evidence, log_path
    )
    result["arrival_renderer_then_visualizer"] = _run_case_subprocess(
        "arrival_renderer_then_viz", evidence, log_path
    )

    cases = [
        result["allow_create_host_false"],
        result["arrival_visualizer_then_renderer"],
        result["arrival_renderer_then_visualizer"],
    ]
    result["ok"] = all(bool(c.get("ok")) for c in cases)
    result["gates"] = {
        "later_holder_reuses_no_second_create": bool(
            result["arrival_visualizer_then_renderer"].get("attach", {}).get("ok")
        )
        and bool(result["arrival_renderer_then_visualizer"].get("attach", {}).get("ok")),
        "descriptor_mismatch_fail_closed": bool(
            result["arrival_visualizer_then_renderer"].get("descriptor_mismatch", {}).get("ok")
        ),
        "one_physics_step_at_most_one_pose_and_offscreen": bool(
            result["arrival_visualizer_then_renderer"].get("one_step_idle", {}).get("ok")
        )
        and bool(result["arrival_renderer_then_visualizer"].get("step_fail_closed", {}).get("ok")),
        "allow_create_host_false_without_host": bool(result["allow_create_host_false"].get("ok")),
        "arrival_orders_single_host_no_second_load": bool(
            result["arrival_visualizer_then_renderer"].get("scene_dedup", {}).get("ok")
        )
        and bool(result["arrival_renderer_then_visualizer"].get("scene_dedup", {}).get("ok")),
    }
    result["all_gates"] = all(result["gates"].values()) and result["ok"]
    _write_json(evidence / "r07_result.json", result)
    _log(log_path, "R07 summary " + json.dumps({"ok": result["ok"], "gates": result["gates"]}, default=str))
    if not result["ok"]:
        raise RuntimeError("R07 self-test did not pass")
    return result


def test_r07_native_context_refcount_and_topologies() -> None:
    run_r07()


def _case_evidence() -> Path:
    return Path(os.environ.get("ISAACLAB_R07_EVIDENCE", str(EVIDENCE)))


if __name__ == "__main__":
    case = "all"
    if len(sys.argv) >= 3 and sys.argv[1] == "--case":
        case = sys.argv[2]
    evidence = _case_evidence()
    evidence.mkdir(parents=True, exist_ok=True)
    if case == "all":
        payload = run_r07(evidence)
        if not payload.get("ok"):
            raise SystemExit("R07 self-test did not pass")
    elif case == "allow_create_false":
        log_path = evidence / "allow_create_false.log"
        payload = test_allow_create_host_false_no_host(log_path)
        (evidence / "allow_create_false_result.json").write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8"
        )
        if not payload.get("ok"):
            raise SystemExit("allow_create_false case failed")
    elif case == "arrival_viz_then_renderer":
        log_path = evidence / "arrival_viz_then_renderer.log"
        payload = test_live_session("visualizer", log_path, evidence, fail_mode="descriptor")
        (evidence / "arrival_viz_then_renderer_result.json").write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8"
        )
        if not payload.get("ok"):
            raise SystemExit("arrival_viz_then_renderer case failed")
    elif case == "arrival_renderer_then_viz":
        log_path = evidence / "arrival_renderer_then_viz.log"
        payload = test_live_session("renderer", log_path, evidence, fail_mode="step")
        (evidence / "arrival_renderer_then_viz_result.json").write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8"
        )
        if not payload.get("ok"):
            raise SystemExit("arrival_renderer_then_viz case failed")
    else:
        raise SystemExit(f"unknown case {case}")
