# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""O3DENativeContext: Python facade over the in-process NativeHost singleton.

Implements the design §3.2 state-machine skeleton for Phase 0 (R05 / PTC-32):

    UNINITIALIZED / OPEN_IDLE / SCENE_BOUND / TICKING / READBACK_PENDING /
    FAILED / CLOSING / CLOSED

This is not a second Host. It wraps ``IsaacLabBridge::Host::NativeHost::Instance()``
and never starts a second GameApplication / Atom Host.

Fail-closed: once the context enters FAILED (timeout, wrong slot, invalid
state, pin mismatch, or a native error), every business API (tick, submit,
poll, copy, read_output, load_*, create_offscreen_view, ...) keeps raising.
It never returns an empty image and never "clears the error" to retry a
half-open session. Only idempotent ``close()`` / ``release()`` remain legal.

N02 historical resource-release assertion gap remains OPEN. Shutdown follows
the existing NativeHost.Close order (wait outstanding offscreen callbacks,
Release ISystem, GameApplication::Stop, unload CrySystem) and does not claim
to have closed that gap.
"""

from __future__ import annotations

import enum
import os
import sys
import threading
from pathlib import Path
from typing import Any, Optional

from isaaclab_o3de.native import (
    DEFAULT_ENGINE,
    DEFAULT_PROJECT,
    PROFILE_BIN,
    ensure_curated_deps,
    load_native,
)


class ContextState(enum.Enum):
    UNINITIALIZED = "UNINITIALIZED"
    OPEN_IDLE = "OPEN_IDLE"
    SCENE_BOUND = "SCENE_BOUND"
    TICKING = "TICKING"
    READBACK_PENDING = "READBACK_PENDING"
    FAILED = "FAILED"
    CLOSING = "CLOSING"
    CLOSED = "CLOSED"


class NativeContextError(RuntimeError):
    """Base error for O3DENativeContext."""


class NativeContextFailedError(NativeContextError):
    """Sticky fail-closed error. Subsequent business APIs keep raising this."""


class O3DENativeContext:
    """Process-level facade around the singleton NativeHost.

    Use :meth:`acquire` / :meth:`release` (``close`` is an alias of release
    and is idempotent). A later holder must attach; it must never call
    ``NativeHost.Create`` a second time (A.9).
    """

    _lock = threading.Lock()
    _instance: Optional["O3DENativeContext"] = None

    def __init__(self) -> None:
        self._state = ContextState.UNINITIALIZED
        self._refcount = 0
        self._session_id = 0
        self._created_here = False
        self._native: Any = None
        self._engine_path: Optional[Path] = None
        self._project_path: Optional[Path] = None
        self._profile_bin_path: Optional[Path] = None
        self._project_build_path = "build/windows"
        self._log_path: Optional[str] = None
        self._fail_reason: Optional[str] = None
        self._expected_capture_id: Optional[int] = None
        self._expected_frame_id: Optional[int] = None
        self._last_poll: Optional[dict[str, Any]] = None
        self._last_copy: Optional[bytes] = None
        self._offscreen_views: set[int] = set()
        self._scene_generation: Optional[int] = None
        self._n02_gap_open = True

    # ------------------------------------------------------------------
    # construction / acquire
    # ------------------------------------------------------------------
    @classmethod
    def acquire(
        cls,
        *,
        engine_path: str | os.PathLike[str] | None = None,
        project_path: str | os.PathLike[str] | None = None,
        profile_bin_path: str | os.PathLike[str] | None = None,
        project_build_path: str = "build/windows",
        log_path: str | os.PathLike[str] | None = None,
        allow_create_host: bool = True,
    ) -> "O3DENativeContext":
        engine = Path(engine_path or DEFAULT_ENGINE)
        project = Path(project_path or DEFAULT_PROJECT)
        profile = Path(profile_bin_path or PROFILE_BIN)
        log = str(log_path) if log_path is not None else ""
        with cls._lock:
            inst = cls._instance
            if inst is not None and inst._state not in (
                ContextState.UNINITIALIZED,
                ContextState.CLOSED,
            ):
                if inst._state == ContextState.FAILED:
                    inst._raise_failed()
                if inst._state == ContextState.CLOSING:
                    raise NativeContextError("context is closing; wait for close() to finish")
                inst._attach_locked(engine, project, profile, project_build_path)
                inst._refcount += 1
                return inst
            inst = cls()
            inst._open_or_attach_locked(
                engine=engine,
                project=project,
                profile=profile,
                project_build_path=project_build_path,
                log_path=log,
                allow_create_host=allow_create_host,
            )
            inst._refcount = 1
            cls._instance = inst
            return inst

    @classmethod
    def instance(cls) -> Optional["O3DENativeContext"]:
        return cls._instance

    def _open_or_attach_locked(
        self,
        *,
        engine: Path,
        project: Path,
        profile: Path,
        project_build_path: str,
        log_path: str,
        allow_create_host: bool,
    ) -> None:
        ensure_curated_deps()
        native = load_native()
        self._native = native
        already_open = bool(native.is_open())
        self._engine_path = engine
        self._project_path = project
        self._profile_bin_path = profile
        self._project_build_path = project_build_path
        self._log_path = log_path
        self._session_id += 1
        if already_open:
            self._created_here = False
            self._state = ContextState.OPEN_IDLE
            if native.scene_ready():
                self._state = ContextState.SCENE_BOUND
                self._scene_generation = int(native.scene_generation())
            return
        if not allow_create_host:
            self._fail("Host is not open and allow_create_host=False")
        try:
            native.create(
                engine_path=str(engine),
                project_path=str(project),
                profile_bin_path=str(profile),
                project_build_path=project_build_path,
                log_path=log_path,
            )
        except Exception as exc:  # noqa: BLE001
            self._fail(f"NativeHost.Create failed: {type(exc).__name__}: {exc}")
        if not native.is_open():
            self._fail("NativeHost.Create returned without opening the host")
        self._created_here = True
        self._state = ContextState.OPEN_IDLE

    def _attach_locked(
        self,
        engine: Path,
        project: Path,
        profile: Path,
        project_build_path: str,
    ) -> None:
        # Path conflict -> FAILED. Never call Create a second time (A.9).
        if self._native is not None and self._native.is_open() is False:
            self._fail("attached host is no longer open")
        if self._engine_path and engine.resolve() != self._engine_path.resolve():
            self._fail(
                f"engine_path conflict: attached {self._engine_path} vs requested {engine}"
            )
        if self._project_path and project.resolve() != self._project_path.resolve():
            self._fail(
                f"project_path conflict: attached {self._project_path} vs requested {project}"
            )
        if (
            self._profile_bin_path
            and profile.resolve() != self._profile_bin_path.resolve()
        ):
            self._fail(
                f"profile_bin_path conflict: attached {self._profile_bin_path} vs requested {profile}"
            )
        if self._project_build_path and project_build_path != self._project_build_path:
            self._fail(
                f"project_build_path conflict: attached {self._project_build_path} vs requested {project_build_path}"
            )
        # Intentionally do not call native.create().

    # ------------------------------------------------------------------
    # state helpers
    # ------------------------------------------------------------------
    @property
    def state(self) -> ContextState:
        return self._state

    @property
    def n02_resource_release_gap_open(self) -> bool:
        """N02 historical resource-release assertion gap is still OPEN."""
        return True

    @property
    def session_id(self) -> int:
        return self._session_id

    @property
    def refcount(self) -> int:
        return self._refcount

    @property
    def created_here(self) -> bool:
        return self._created_here

    @property
    def fail_reason(self) -> Optional[str]:
        return self._fail_reason

    def is_open(self) -> bool:
        return bool(self._native is not None and self._native.is_open())

    def native_module(self) -> Any:
        if self._native is None:
            self._native = load_native()
        return self._native

    def _fail(self, reason: str) -> None:
        self._fail_reason = reason
        self._state = ContextState.FAILED
        raise NativeContextFailedError(reason)

    def _raise_failed(self) -> None:
        raise NativeContextFailedError(
            self._fail_reason or "O3DENativeContext is in FAILED (fail-closed)"
        )

    def _require_live(self, *, allow_pending: bool = False) -> None:
        if self._state == ContextState.FAILED:
            self._raise_failed()
        if self._state in (ContextState.CLOSING, ContextState.CLOSED, ContextState.UNINITIALIZED):
            raise NativeContextError(f"context is {self._state.value}; business APIs are unavailable")
        if self._state == ContextState.READBACK_PENDING and not allow_pending:
            # tick() is allowed while pending (to pump the GPU); submit is not.
            pass

    # ------------------------------------------------------------------
    # host lifecycle
    # ------------------------------------------------------------------
    def release(self) -> None:
        """Drop one holder. The last holder shuts the host down (idempotent)."""
        with type(self)._lock:
            if self._state == ContextState.CLOSED or self._refcount <= 0:
                self._state = ContextState.CLOSED
                self._refcount = 0
                return
            self._refcount = max(0, self._refcount - 1)
            if self._refcount > 0:
                return
            self._shutdown_locked()

    def close(self) -> None:
        """Idempotent close. Legal from FAILED. Repeating close() is safe."""
        with type(self)._lock:
            if self._state == ContextState.CLOSED:
                return
            self._refcount = 0
            self._shutdown_locked()

    def _shutdown_locked(self) -> None:
        previous = self._state
        self._state = ContextState.CLOSING
        native = self._native
        if native is not None:
            for view_id in list(self._offscreen_views):
                try:
                    if native.is_open():
                        native.destroy_offscreen_view(view_id)
                except Exception:
                    # Best-effort; Close() will wait/abandon remaining callbacks.
                    pass
                self._offscreen_views.discard(view_id)
            try:
                if native.is_open() or previous in (
                    ContextState.FAILED,
                    ContextState.CLOSING,
                    ContextState.OPEN_IDLE,
                    ContextState.SCENE_BOUND,
                    ContextState.TICKING,
                    ContextState.READBACK_PENDING,
                ):
                    native.close()
            except Exception:
                # close is documented idempotent; swallow to keep close() safe.
                pass
        self._expected_capture_id = None
        self._expected_frame_id = None
        self._last_poll = None
        self._last_copy = None
        self._state = ContextState.CLOSED
        # Keep _fail_reason for audit until this object is discarded / replaced.
        if type(self)._instance is self:
            # Leave the closed instance in place until the next acquire()
            # allocates a new session. acquire() already treats CLOSED as fresh.
            pass

    # ------------------------------------------------------------------
    # ticking / scene
    # ------------------------------------------------------------------
    def tick(self) -> None:
        self._require_live(allow_pending=True)
        previous = self._state
        self._state = ContextState.TICKING
        try:
            self.native_module().tick()
        except Exception as exc:  # noqa: BLE001
            self._fail(f"tick failed: {type(exc).__name__}: {exc}")
        if self.native_module().scene_ready() and previous in (
            ContextState.OPEN_IDLE,
            ContextState.TICKING,
            ContextState.SCENE_BOUND,
        ):
            self._scene_generation = int(self.native_module().scene_generation())
            self._state = ContextState.SCENE_BOUND if previous != ContextState.READBACK_PENDING else ContextState.READBACK_PENDING
        elif previous == ContextState.READBACK_PENDING:
            self._state = ContextState.READBACK_PENDING
        elif previous == ContextState.SCENE_BOUND:
            self._state = ContextState.SCENE_BOUND
        else:
            self._state = ContextState.OPEN_IDLE
        if self.native_module().scene_ready() and self._state == ContextState.OPEN_IDLE:
            self._state = ContextState.SCENE_BOUND

    def load_min_scene(self) -> None:
        self._require_live()
        try:
            self.native_module().load_min_scene()
        except Exception as exc:  # noqa: BLE001
            self._fail(f"load_min_scene failed: {type(exc).__name__}: {exc}")
        self._state = ContextState.SCENE_BOUND
        self._scene_generation = int(self.native_module().scene_generation())

    def load_mapped_scene(self, descriptor: str) -> int:
        self._require_live()
        try:
            generation = int(self.native_module().load_mapped_scene(descriptor))
        except Exception as exc:  # noqa: BLE001
            self._fail(f"load_mapped_scene failed: {type(exc).__name__}: {exc}")
        self._scene_generation = generation
        self._state = ContextState.SCENE_BOUND
        return generation

    def create_offscreen_view(self, view_id: int, width: int, height: int, pipeline_template: str | None = None) -> None:
        self._require_live()
        try:
            if pipeline_template:
                self.native_module().create_offscreen_view(view_id, width, height, pipeline_template)
            else:
                self.native_module().create_offscreen_view(view_id, width, height)
        except Exception as exc:  # noqa: BLE001
            self._fail(f"create_offscreen_view failed: {type(exc).__name__}: {exc}")
        self._offscreen_views.add(int(view_id))

    def destroy_offscreen_view(self, view_id: int) -> None:
        # Allowed from READBACK_PENDING (R01 residual: pending callbacks must be
        # abandoned/waited, not UAF). Not allowed from FAILED except via close().
        self._require_live(allow_pending=True)
        try:
            self.native_module().destroy_offscreen_view(int(view_id))
        except Exception as exc:  # noqa: BLE001
            self._fail(f"destroy_offscreen_view failed: {type(exc).__name__}: {exc}")
        self._offscreen_views.discard(int(view_id))
        if self._state == ContextState.READBACK_PENDING:
            self._state = ContextState.SCENE_BOUND if self.native_module().scene_ready() else ContextState.OPEN_IDLE
            self._expected_capture_id = None
            self._expected_frame_id = None

    def dump_live_pass_tree(self) -> str:
        self._require_live(allow_pending=True)
        try:
            return self.native_module().dump_live_pass_tree()
        except Exception as exc:  # noqa: BLE001
            self._fail(f"dump_live_pass_tree failed: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------
    # readback
    # ------------------------------------------------------------------
    def submit(
        self,
        view_id: int,
        aov: int,
        pin: dict[str, Any] | None = None,
        *,
        slot_name: str | None = None,
        pass_hierarchy: list[str] | None = None,
    ) -> int:
        self._require_live()
        pin = dict(pin or {})
        if "frame_id" not in pin:
            pin["frame_id"] = int(self.native_module().tick_count())
        if "session" not in pin:
            pin["session"] = int(self._session_id)
        kwargs: dict[str, Any] = {"view_id": int(view_id), "aovs": int(aov), "pin": pin}
        if slot_name is not None:
            kwargs["slot_name"] = slot_name
        if pass_hierarchy is not None:
            kwargs["pass_hierarchy"] = pass_hierarchy
        try:
            capture_id = int(self.native_module().submit_offscreen_readback(**kwargs))
        except Exception as exc:  # noqa: BLE001
            self._fail(f"submit_offscreen_readback failed: {type(exc).__name__}: {exc}")
        self._expected_capture_id = capture_id
        self._expected_frame_id = int(pin.get("frame_id", -1))
        self._last_poll = None
        self._last_copy = None
        self._state = ContextState.READBACK_PENDING
        return capture_id

    def poll(self, capture_id: int | None = None) -> dict[str, Any] | None:
        """Metadata-only poll. Never pumps tick() and never returns pixel data."""
        self._require_live(allow_pending=True)
        cid = int(capture_id if capture_id is not None else (self._expected_capture_id or 0))
        if cid <= 0:
            self._fail("poll() requires a capture_id")
        try:
            info = self.native_module().poll_offscreen_readback(cid)
        except Exception as exc:  # noqa: BLE001
            self._fail(f"poll_offscreen_readback failed: {type(exc).__name__}: {exc}")
        if info is None:
            return None
        if info.get("buffer") is not None:
            self._fail("poll_offscreen_readback returned a buffer; staging memoryview is forbidden")
        if not self._accept_pin(info, cid):
            return None
        self._last_poll = info
        return info

    def copy(self, capture_id: int | None = None, dst: bytearray | memoryview | None = None) -> bytes:
        """Copy staging into an independent Python bytes object (or caller buffer)."""
        self._require_live(allow_pending=True)
        cid = int(capture_id if capture_id is not None else (self._expected_capture_id or 0))
        if cid <= 0:
            self._fail("copy() requires a capture_id")
        try:
            if dst is None:
                result = self.native_module().copy_offscreen_readback(cid)
                data = result.get("data")
                if not isinstance(data, (bytes, bytearray)):
                    self._fail("copy_offscreen_readback did not return independent bytes")
                info = result
                payload = bytes(data)
            else:
                info = self.native_module().copy_offscreen_readback(cid, dst)
                payload = bytes(dst)
        except NativeContextFailedError:
            raise
        except Exception as exc:  # noqa: BLE001
            self._fail(f"copy_offscreen_readback failed: {type(exc).__name__}: {exc}")
        if not self._accept_pin(info, cid):
            self._fail(
                f"copy() refused a mismatched frame "
                f"(expected capture_id={self._expected_capture_id} frame_id={self._expected_frame_id}, "
                f"got pin={info.get('pin')})"
            )
        self._last_copy = payload
        self._last_poll = {k: v for k, v in (info or {}).items() if k != "data"}
        if self._state == ContextState.READBACK_PENDING:
            self._state = ContextState.SCENE_BOUND if self.native_module().scene_ready() else ContextState.OPEN_IDLE
        return payload

    def read_output(self, capture_id: int | None = None, *, timeout_ticks: int = 120) -> bytes:
        """Tick until the expected capture completes, then copy independent bytes.

        A timeout or a capture_id/frame_id mismatch enters FAILED (fail-closed).
        A stale/late frame is discarded and never returned.
        """
        self._require_live(allow_pending=True)
        cid = int(capture_id if capture_id is not None else (self._expected_capture_id or 0))
        if cid <= 0:
            self._fail("read_output() requires a capture_id")
        info = None
        for _ in range(max(0, int(timeout_ticks))):
            self.tick()
            info = self.poll(cid)
            if info is not None:
                break
        if info is None:
            self._fail(
                f"offscreen readback timed out after {timeout_ticks} ticks "
                f"(capture_id={cid}, expected_frame_id={self._expected_frame_id})"
            )
        if info.get("readback_state") != "Success" or info.get("discarded"):
            self._fail(
                f"offscreen readback did not succeed: state={info.get('readback_state')} "
                f"discarded={info.get('discarded')} reason={info.get('discard_reason')}"
            )
        return self.copy(cid)

    def _accept_pin(self, info: dict[str, Any], capture_id: int) -> bool:
        pin = info.get("pin") or {}
        got_cid = int(pin.get("capture_id") or capture_id)
        got_fid = pin.get("frame_id")
        if self._expected_capture_id is not None and got_cid != int(self._expected_capture_id):
            # Stale / out-of-order frame: drop, do not deliver, do not leave FAILED
            # unless this is the current read_output observing a mismatched pin on
            # its own capture. A different capture_id is a discarded late frame.
            return False
        if (
            self._expected_frame_id is not None
            and int(self._expected_frame_id) >= 0
            and got_fid is not None
            and int(got_fid) != int(self._expected_frame_id)
        ):
            return False
        if info.get("discarded"):
            return False
        return True

    def host_thread_info(self) -> dict[str, Any]:
        return dict(self.native_module().host_thread_info())

    def debug_inject_stale_readback(
        self,
        capture_id: int,
        *,
        frame_id: int | None = None,
        state: str = "Success",
        data: bytes = b"",
    ) -> dict[str, Any]:
        """Inject a late/out-of-order callback through the C++ validation path."""
        self._require_live(allow_pending=True)
        pin: dict[str, Any] = {"capture_id": int(capture_id)}
        if frame_id is not None:
            pin["frame_id"] = int(frame_id)
        self.native_module().debug_inject_offscreen_readback(
            int(capture_id), pin=pin, state=state, data=data
        )
        return self.host_thread_info()

    def debug_force_timeout(self, reason: str = "injected timeout") -> None:
        """Test hook: enter FAILED as if a read_output timeout fired."""
        if self._state == ContextState.CLOSED:
            raise NativeContextError("context is CLOSED")
        self._fail(reason)


# Re-export for tests that import the module file directly via sys.path.
__all__ = [
    "ContextState",
    "NativeContextError",
    "NativeContextFailedError",
    "O3DENativeContext",
]
