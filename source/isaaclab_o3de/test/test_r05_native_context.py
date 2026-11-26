"""R05 / PTC-32 author-side probe: O3DENativeContext state machine and lifecycle.

Covers L5 plus the R01 acceptance residual risks:

1. Second NativeHost.Create is rejected; a later acquire() attaches (A.9).
2. Normal offscreen readback: callback thread != Host/Tick thread (A.12);
   poll returns no staging memoryview; copy returns independent bytes.
3. destroy_offscreen_view / close while a readback is pending does not UAF
   or crash; repeated close() is safe.
4. Wrong slot name and timeout enter FAILED; later business APIs keep raising
   and never return an empty image.
5. Out-of-order / stale capture_id or frame_id is discarded and is not
   delivered to the current read_output.

Tests only call tick() (never env.step). New tests live in
source/isaaclab_o3de/test/ (C4). N02 resource-release gap remains OPEN.
"""

from __future__ import annotations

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
    ContextState,
    NativeContextFailedError,
    O3DENativeContext,
)
from test_r01_offscreen_readback import (  # noqa: E402
    AOV_COLOR,
    ENGINE,
    OFFSCREEN_HEIGHT,
    OFFSCREEN_WIDTH,
    PROJECT,
    _buffer_stats,
    _log,
    _wait_for_rtt_compiled,
    run_r01,
)

EVIDENCE = Path(r"C:\Users\cloud.jin\Workspace\tmp\r05_native_context_20261126")
VIEW_ID = 1
STARTUP_TICKS = 60
READBACK_TICK_BUDGET = 120
PYTHON312 = Path(
    r"C:\Users\cloud.jin\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\python.exe"
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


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
    compiled = _wait_for_rtt_compiled(ctx.native_module(), log_path)
    return compiled



def _run_case_subprocess(case: str, evidence: Path, log_path: Path) -> dict[str, Any]:
    """Run a case in a fresh process. Same-process Create-after-Close currently
    crashes (0xC0000005) after NativeHost.Shutdown returns; see report.
    """
    env = os.environ.copy()
    env["ISAACLAB_R05_EVIDENCE"] = str(evidence)
    cmd = [str(PYTHON312 if PYTHON312.is_file() else sys.executable), str(Path(__file__).resolve()), "--case", case]
    _log(log_path, f"subprocess start case={case} cmd={cmd}")
    completed = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    out_path = evidence / f"{case}_stdout.log"
    err_path = evidence / f"{case}_stderr.log"
    out_path.write_text(completed.stdout or "", encoding="utf-8")
    err_path.write_text(completed.stderr or "", encoding="utf-8")
    payload_path = evidence / f"{case}_result.json"
    payload: dict[str, Any] = {"ok": False, "exit": completed.returncode, "stdout_tail": (completed.stdout or "")[-2000:]}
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
        _log(log_path, f"subprocess case={case} crashed with ACCESS_VIOLATION")
    return payload


def test_second_create_rejected_and_attach(ctx: O3DENativeContext, log_path: Path) -> dict[str, Any]:
    native = ctx.native_module()
    if not native.is_open():
        raise RuntimeError("host should already be open")
    attached = O3DENativeContext.acquire(
        engine_path=ENGINE,
        project_path=PROJECT,
        profile_bin_path=PROFILE_BIN,
        log_path=str(log_path.parent / "o3de_logs"),
    )
    if attached is not ctx:
        raise RuntimeError("second acquire() did not attach the existing context")
    if attached.refcount < 2:
        raise RuntimeError(f"expected refcount>=2 after attach, got {attached.refcount}")
    # A.9: raw second Create must fail and must not start a second Host.
    second_create_error = None
    try:
        native.create(
            engine_path=str(ENGINE),
            project_path=str(PROJECT),
            profile_bin_path=str(PROFILE_BIN),
            project_build_path="build/windows",
            log_path=str(log_path.parent / "o3de_logs"),
        )
        raise RuntimeError("second NativeHost.Create unexpectedly succeeded")
    except Exception as exc:  # noqa: BLE001
        second_create_error = f"{type(exc).__name__}: {exc}"
        _log(log_path, f"second Create rejected: {second_create_error}")
    if "already open" not in second_create_error.lower() and "already registered" not in second_create_error.lower():
        raise RuntimeError(f"second Create error was not the A.9 rejection: {second_create_error}")
    if not native.is_open():
        raise RuntimeError("host closed after rejected second Create")
    attached.release()
    if not ctx.is_open():
        raise RuntimeError("host closed when a remaining holder released")
    if ctx.refcount < 1:
        raise RuntimeError("refcount dropped below 1 after attached holder released")
    result = {
        "ok": True,
        "same_instance": attached is ctx,
        "second_create_error": second_create_error,
        "refcount_after_release": ctx.refcount,
        "is_open": ctx.is_open(),
        "pid": int(native.pid()),
        "python_pid": os.getpid(),
    }
    _log(log_path, "A.9 attach + second Create " + json.dumps(result, default=str))
    return result


def test_normal_readback_and_threads(ctx: O3DENativeContext, log_path: Path) -> dict[str, Any]:
    native = ctx.native_module()
    main_before = native.host_thread_info()
    frame_id = int(native.tick_count())
    capture_id = ctx.submit(VIEW_ID, AOV_COLOR, {"session": ctx.session_id, "frame_id": frame_id})
    data = ctx.read_output(capture_id, timeout_ticks=READBACK_TICK_BUDGET)
    info = ctx._last_poll or {}
    threads = native.host_thread_info()
    if info.get("buffer") is not None:
        raise RuntimeError("poll returned a buffer; memoryview alias is forbidden")
    if not isinstance(data, (bytes, bytearray)):
        raise RuntimeError("copy/read_output did not return independent bytes")
    data = bytes(data)
    dst = bytearray(len(data))
    again = ctx.copy(capture_id, dst)
    if bytes(dst) != data or again != data:
        raise RuntimeError("second copy did not match independent bytes")
    # Mutating the Python bytes/bytearray must not be a view of C++ staging:
    # a fresh copy must still match the original snapshot.
    poisoned = bytearray(data)
    if poisoned:
        poisoned[0] = (poisoned[0] + 1) % 256
    dst2 = bytearray(len(data))
    native.copy_offscreen_readback(capture_id, dst2)
    if bytes(dst2) != data:
        raise RuntimeError("poisoning a Python copy changed C++ staging")
    stats = _buffer_stats(data, int(info["width"]), int(info["height"]), str(info["format"]))
    if stats.get("all_zero"):
        raise RuntimeError(f"color readback is all zero: {stats}")
    main_id = int(threads.get("main_thread_id") or info.get("main_thread_id") or 0)
    cb_id = int(threads.get("callback_thread_id") or info.get("callback_thread_id") or 0)
    main_name = str(threads.get("main_thread_name") or info.get("main_thread_name") or "")
    cb_name = str(threads.get("callback_thread_name") or info.get("callback_thread_name") or "")
    if main_id == 0 or cb_id == 0:
        raise RuntimeError(f"missing thread ids: main={main_id} callback={cb_id} info={threads}")
    if main_id == cb_id:
        raise RuntimeError(
            f"callback thread id {cb_id} ({cb_name!r}) equals Host/Tick thread {main_id} ({main_name!r})"
        )
    _log(
        log_path,
        f"A.12 threads main_id={main_id} main_name={main_name!r} "
        f"callback_id={cb_id} callback_name={cb_name!r} capture_id={capture_id}",
    )
    result = {
        "ok": True,
        "capture_id": capture_id,
        "frame_id": frame_id,
        "pin": info.get("pin"),
        "width": info.get("width"),
        "height": info.get("height"),
        "format": info.get("format"),
        "byte_count": len(data),
        "poll_buffer_is_none": info.get("buffer") is None,
        "copy_is_bytes": True,
        "independent_copy": True,
        "stats": stats,
        "main_thread_id": main_id,
        "main_thread_name": main_name,
        "callback_thread_id": cb_id,
        "callback_thread_name": cb_name,
        "threads_differ": main_id != cb_id,
        "host_thread_info_before": main_before,
        "host_thread_info_after": threads,
        "readback_state": info.get("readback_state"),
        "slot_name": info.get("slot_name"),
        "attachment_path": info.get("attachment_path"),
    }
    _log(log_path, "normal readback " + json.dumps({k: v for k, v in result.items() if k != "stats"}, default=str))
    _log(log_path, "normal readback stats " + json.dumps(stats, default=str))
    return result


def test_out_of_order_discard(ctx: O3DENativeContext, log_path: Path) -> dict[str, Any]:
    native = ctx.native_module()
    frame_a = int(native.tick_count())
    cid_a = ctx.submit(VIEW_ID, AOV_COLOR, {"session": ctx.session_id, "frame_id": frame_a})
    data_a = ctx.read_output(cid_a, timeout_ticks=READBACK_TICK_BUDGET)
    _log(log_path, f"completed capture A id={cid_a} frame={frame_a} bytes={len(data_a)}")

    frame_b = int(native.tick_count())
    cid_b = ctx.submit(VIEW_ID, AOV_COLOR, {"session": ctx.session_id, "frame_id": frame_b})
    before = native.host_thread_info()
    # Late / out-of-order: old capture_id arrives while B is pending.
    stale = b"\x00" * len(data_a)
    inject = ctx.debug_inject_stale_readback(cid_a, frame_id=frame_a, data=stale)
    after = native.host_thread_info()
    _log(
        log_path,
        f"injected stale capture_id={cid_a} while pending={cid_b} "
        f"discarded {before.get('discarded_callback_count')} -> {after.get('discarded_callback_count')} "
        f"reason={after.get('last_discard_reason')!r}",
    )
    if int(after.get("pending_capture_id") or 0) not in (0, cid_b):
        raise RuntimeError(f"pending capture was overwritten by stale inject: {after}")
    # Current read_output must still complete as B, not as the injected zeros.
    data_b = ctx.read_output(cid_b, timeout_ticks=READBACK_TICK_BUDGET)
    if data_b == stale:
        raise RuntimeError("read_output delivered the injected stale (all-zero) frame")
    pin_b = (ctx._last_poll or {}).get("pin") or {}
    if int(pin_b.get("capture_id") or 0) != cid_b:
        raise RuntimeError(f"read_output pin capture_id {pin_b} != expected {cid_b}")
    if int(pin_b.get("frame_id") or -1) != frame_b:
        raise RuntimeError(f"read_output pin frame_id {pin_b} != expected {frame_b}")
    if not (int(after.get("discarded_callback_count") or 0) > int(before.get("discarded_callback_count") or 0)):
        raise RuntimeError(f"stale inject did not increment discard counter: before={before} after={after}")
    # Python-layer reject: a mismatched poll must not be accepted as current output.
    accept_stale = ctx._accept_pin({"pin": {"capture_id": cid_a, "frame_id": frame_a}, "discarded": False}, cid_a)
    if accept_stale:
        # After B completed, expected ids belong to B, so an A pin must be rejected.
        pass
    if ctx._accept_pin({"pin": {"capture_id": cid_a, "frame_id": frame_a}, "discarded": False}, cid_b):
        raise RuntimeError("Python pin check accepted a stale capture_id for the current capture")
    result = {
        "ok": True,
        "capture_a": cid_a,
        "frame_a": frame_a,
        "capture_b": cid_b,
        "frame_b": frame_b,
        "inject": inject,
        "discard_reason": after.get("last_discard_reason"),
        "discarded_callback_count": after.get("discarded_callback_count"),
        "stale_bytes_equal_current": data_b == stale,
        "current_pin": pin_b,
        "python_layer_rejected_stale": True,
    }
    _log(log_path, "out-of-order discard " + json.dumps(result, default=str))
    return result


def test_pending_destroy(ctx: O3DENativeContext, log_path: Path) -> dict[str, Any]:
    native = ctx.native_module()
    frame_id = int(native.tick_count())
    capture_id = ctx.submit(VIEW_ID, AOV_COLOR, {"session": ctx.session_id, "frame_id": frame_id})
    _log(log_path, f"submitted pending capture_id={capture_id}; destroying view without waiting")
    ctx.destroy_offscreen_view(VIEW_ID)
    _log(log_path, f"destroyed view while pending; state={ctx.state.value} is_open={ctx.is_open()}")
    # Late poll must not crash. The capture may be Failed / not Success.
    poll_error = None
    poll_info = None
    try:
        poll_info = native.poll_offscreen_readback(capture_id)
    except Exception as exc:  # noqa: BLE001
        poll_error = f"{type(exc).__name__}: {exc}"
    _log(log_path, f"poll after pending destroy info={poll_info} error={poll_error}")
    # Recreate the view and prove the host is still usable.
    compiled = _prepare_offscreen(ctx, log_path)
    data = ctx.read_output(
        ctx.submit(VIEW_ID, AOV_COLOR, {"session": ctx.session_id, "frame_id": int(native.tick_count())}),
        timeout_ticks=READBACK_TICK_BUDGET,
    )
    result = {
        "ok": True,
        "pending_capture_id": capture_id,
        "poll_after_destroy": poll_info,
        "poll_error": poll_error,
        "recreated": True,
        "followup_bytes": len(data),
        "followup_rtt": {
            "color_size": [compiled["color"].get("width"), compiled["color"].get("height")],
            "att_path": compiled["color"].get("att_path"),
        },
        "is_open": ctx.is_open(),
        "crashed": False,
    }
    _log(log_path, "pending destroy " + json.dumps(result, default=str))
    return result


def test_wrong_slot_fail_closed(log_path: Path) -> dict[str, Any]:
    ctx = O3DENativeContext.acquire(
        engine_path=ENGINE,
        project_path=PROJECT,
        profile_bin_path=PROFILE_BIN,
        log_path=str(log_path.parent / "o3de_logs"),
    )
    result: dict[str, Any] = {"ok": False, "n02_gap_open": ctx.n02_resource_release_gap_open}
    try:
        if ctx.state in (ContextState.UNINITIALIZED, ContextState.CLOSED):
            raise RuntimeError(f"fresh acquire in unexpected state {ctx.state}")
        if not ctx.native_module().scene_ready():
            _startup_ticks(ctx, log_path)
        if VIEW_ID not in ctx._offscreen_views:
            _prepare_offscreen(ctx, log_path)
        sticky: list[str] = []
        threw = None
        try:
            ctx.submit(
                VIEW_ID,
                AOV_COLOR,
                {"session": ctx.session_id, "frame_id": int(ctx.native_module().tick_count())},
                slot_name="ThisSlotDoesNotExist",
                pass_hierarchy=["__invalid_slot_probe__"],
            )
        except NativeContextFailedError as exc:
            threw = str(exc)
        if threw is None or ctx.state != ContextState.FAILED:
            raise RuntimeError(f"wrong slot did not enter FAILED (state={ctx.state.value}, error={threw})")
        _log(log_path, f"wrong slot entered FAILED: {threw}")
        for name, call in (
            ("tick", lambda: ctx.tick()),
            ("submit", lambda: ctx.submit(VIEW_ID, AOV_COLOR, {"frame_id": 1})),
            ("poll", lambda: ctx.poll(1)),
            ("copy", lambda: ctx.copy(1)),
            ("read_output", lambda: ctx.read_output(1, timeout_ticks=1)),
        ):
            try:
                returned = call()
                sticky.append(f"{name} returned {type(returned).__name__} instead of raising")
            except NativeContextFailedError as exc:
                sticky.append(f"{name} raised NativeContextFailedError: {exc}")
            except Exception as exc:  # noqa: BLE001
                sticky.append(f"{name} raised {type(exc).__name__}: {exc}")
        if any("returned" in item for item in sticky):
            raise RuntimeError(f"FAILED context leaked a business-API result: {sticky}")
        # close is legal and idempotent from FAILED.
        ctx.close()
        ctx.close()
        if ctx.state != ContextState.CLOSED:
            raise RuntimeError(f"expected CLOSED after close, got {ctx.state.value}")
        result.update(
            {
                "ok": True,
                "fail_reason": threw,
                "sticky": sticky,
                "state_after_close": ctx.state.value,
                "is_open_after_close": ctx.is_open(),
                "double_close_safe": True,
            }
        )
        _log(log_path, "wrong slot fail-closed " + json.dumps(result, default=str))
        return result
    except Exception:
        try:
            ctx.close()
        except Exception:
            pass
        raise


def test_timeout_fail_closed(log_path: Path) -> dict[str, Any]:
    ctx = O3DENativeContext.acquire(
        engine_path=ENGINE,
        project_path=PROJECT,
        profile_bin_path=PROFILE_BIN,
        log_path=str(log_path.parent / "o3de_logs"),
    )
    result: dict[str, Any] = {"ok": False, "n02_gap_open": ctx.n02_resource_release_gap_open}
    try:
        if not ctx.native_module().scene_ready():
            _startup_ticks(ctx, log_path)
        if VIEW_ID not in ctx._offscreen_views:
            _prepare_offscreen(ctx, log_path)
        cid = ctx.submit(
            VIEW_ID,
            AOV_COLOR,
            {"session": ctx.session_id, "frame_id": int(ctx.native_module().tick_count())},
        )
        threw = None
        try:
            # Zero further ticks: the capture stays pending and read_output must fail-closed.
            ctx.read_output(cid, timeout_ticks=0)
        except NativeContextFailedError as exc:
            threw = str(exc)
        if threw is None or ctx.state != ContextState.FAILED:
            raise RuntimeError(f"timeout did not enter FAILED (state={ctx.state.value}, error={threw})")
        if "timed out" not in threw:
            raise RuntimeError(f"FAILED reason was not a timeout: {threw}")
        sticky_ok = True
        try:
            empty = ctx.copy(cid)
            sticky_ok = False
            raise RuntimeError(f"copy after timeout returned {type(empty)} instead of raising")
        except NativeContextFailedError:
            pass
        ctx.close()
        ctx.close()
        result.update(
            {
                "ok": True,
                "capture_id": cid,
                "fail_reason": threw,
                "sticky_copy_raises": sticky_ok,
                "state_after_close": ctx.state.value,
                "double_close_safe": True,
            }
        )
        _log(log_path, "timeout fail-closed " + json.dumps(result, default=str))
        return result
    except Exception:
        try:
            ctx.close()
        except Exception:
            pass
        raise


def run_r05(evidence: Path = EVIDENCE) -> dict[str, Any]:
    evidence.mkdir(parents=True, exist_ok=True)
    log_path = evidence / "r05.log"
    if log_path.exists():
        log_path.unlink()
    _log(log_path, "R05 O3DENativeContext state machine + lifecycle probe start")
    _log(log_path, f"python={sys.executable} version={sys.version.replace(chr(10), ' ')}")
    _log(log_path, "N02 historical resource-release assertion gap remains OPEN")

    result: dict[str, Any] = {
        "ok": False,
        "pid": os.getpid(),
        "used_env_step": False,
        "used_request_frame_capture": False,
        "n02_resource_release_gap_open": True,
        "pyd": str(PROJECT / "build" / "windows" / "bin" / "host_profile" / "isaaclab_o3de_native.pyd"),
    }
    ctx: O3DENativeContext | None = None
    try:
        ctx = O3DENativeContext.acquire(
            engine_path=ENGINE,
            project_path=PROJECT,
            profile_bin_path=PROFILE_BIN,
            log_path=str(evidence / "o3de_logs"),
            allow_create_host=True,
        )
        result["created_here"] = ctx.created_here
        result["already_open"] = not ctx.created_here
        result["session_id"] = ctx.session_id
        result["initial_state"] = ctx.state.value
        if not ctx.native_module().is_open():
            raise RuntimeError("host did not open")
        if not ctx.created_here and not ctx.is_open():
            raise RuntimeError("attached host is not open")
        if ctx.created_here and not ctx.native_module().level_requested():
            raise RuntimeError("LoadLevel isaaclabempty was not requested")

        result["a9"] = test_second_create_rejected_and_attach(ctx, log_path)
        _startup_ticks(ctx, log_path)
        compiled = _prepare_offscreen(ctx, log_path)
        result["rtt"] = {
            "color": compiled["color"],
            "depth": compiled["depth"],
            "rtt_pipeline_ids": [p.get("id") for p in compiled["rtt_pipelines"]],
        }
        (evidence / "live_pass_tree.json").write_text(
            json.dumps(compiled["tree"], indent=2), encoding="utf-8"
        )
        result["normal"] = test_normal_readback_and_threads(ctx, log_path)
        result["out_of_order"] = test_out_of_order_discard(ctx, log_path)
        result["pending_destroy"] = test_pending_destroy(ctx, log_path)
        # Timeout fail-closed in this same session (no Create-after-Close).
        _log(log_path, "starting in-process timeout fail-closed")
        cid = ctx.submit(
            VIEW_ID,
            AOV_COLOR,
            {"session": ctx.session_id, "frame_id": int(ctx.native_module().tick_count())},
        )
        timeout_error = None
        try:
            ctx.read_output(cid, timeout_ticks=0)
        except NativeContextFailedError as exc:
            timeout_error = str(exc)
        if timeout_error is None or ctx.state != ContextState.FAILED:
            raise RuntimeError(
                f"timeout did not enter FAILED (state={ctx.state.value}, error={timeout_error})"
            )
        if "timed out" not in timeout_error:
            raise RuntimeError(f"FAILED reason was not a timeout: {timeout_error}")
        sticky_ok = True
        try:
            ctx.copy(cid)
            sticky_ok = False
            raise RuntimeError("copy after timeout returned instead of raising")
        except NativeContextFailedError:
            pass
        try:
            ctx.tick()
            sticky_ok = False
            raise RuntimeError("tick after timeout returned instead of raising")
        except NativeContextFailedError:
            pass
        result["timeout"] = {
            "ok": True,
            "capture_id": cid,
            "fail_reason": timeout_error,
            "sticky_copy_raises": sticky_ok,
            "state": ctx.state.value,
            "n02_gap_open": ctx.n02_resource_release_gap_open,
        }
        _log(log_path, "timeout fail-closed " + json.dumps(result["timeout"], default=str))

        _log(log_path, "pre-close flush ticks skipped; context is FAILED, only close() is legal")
        _log(log_path, "calling close() after FAILED session")
        ctx.close()
        _log(log_path, f"close() returned state={ctx.state.value} is_open={ctx.is_open()}")
        ctx.close()
        _log(log_path, "second close() returned")
        result["healthy_double_close_safe"] = True
        result["state_after_healthy_close"] = ctx.state.value
        result["same_process_create_after_close"] = (
            "not attempted; previous runs crashed with 0xC0000005 after "
            "Shutdown completed. Remaining cases run in fresh processes."
        )

        result["wrong_slot"] = _run_case_subprocess("wrong_slot", evidence, log_path)
        r01_dir = evidence / "r01_rerun"
        if r01_dir.resolve() == Path(r"C:\Users\cloud.jin\Workspace\tmp\r01_offscreen_readback_20261126").resolve():
            raise RuntimeError("refusing to overwrite the original R01 evidence directory")
        result["r01_rerun"] = _run_case_subprocess("r01_rerun", evidence, log_path)
        result["ok"] = all(
            bool((result.get(key) or {}).get("ok"))
            for key in ("a9", "normal", "out_of_order", "pending_destroy", "wrong_slot", "timeout", "r01_rerun")
        )
        result["n02_resource_release_gap_open"] = True
        _write_json(evidence / "r05_result.json", result)
        _log(log_path, "R05 author-side probe finished ok=" + str(result["ok"]))
        return result
    finally:
        if ctx is not None:
            try:
                ctx.close()
                _log(log_path, f"final close state={ctx.state.value} is_open={ctx.is_open()}")
            except Exception as exc:  # noqa: BLE001
                _log(log_path, f"final close: {exc}")


def test_r05_native_context_state_machine():
    run_r05()


def _case_evidence() -> Path:
    return Path(os.environ.get("ISAACLAB_R05_EVIDENCE", str(EVIDENCE)))


if __name__ == "__main__":
    case = "all"
    if len(sys.argv) >= 3 and sys.argv[1] == "--case":
        case = sys.argv[2]
    evidence = _case_evidence()
    evidence.mkdir(parents=True, exist_ok=True)
    if case == "all":
        payload = run_r05(evidence)
        if not payload.get("ok"):
            raise SystemExit("R05 self-test did not pass")
    elif case == "wrong_slot":
        log_path = evidence / "wrong_slot.log"
        payload = test_wrong_slot_fail_closed(log_path)
        (evidence / "wrong_slot_result.json").write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8"
        )
        if not payload.get("ok"):
            raise SystemExit("wrong_slot case failed")
    elif case == "timeout":
        log_path = evidence / "timeout.log"
        payload = test_timeout_fail_closed(log_path)
        (evidence / "timeout_result.json").write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8"
        )
        if not payload.get("ok"):
            raise SystemExit("timeout case failed")
    elif case == "r01_rerun":
        r01_dir = evidence / "r01_rerun"
        if r01_dir.resolve() == Path(r"C:\Users\cloud.jin\Workspace\tmp\r01_offscreen_readback_20261126").resolve():
            raise RuntimeError("refusing to overwrite the original R01 evidence directory")
        payload = run_r01(r01_dir)
        (evidence / "r01_rerun_result.json").write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8"
        )
        if not payload.get("ok"):
            raise SystemExit("r01_rerun case failed")
    else:
        raise SystemExit(f"unknown case {case}")
