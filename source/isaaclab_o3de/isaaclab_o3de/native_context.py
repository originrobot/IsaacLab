# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""O3DENativeContext: Python facade over the in-process NativeHost singleton.

Implements the design §3 state machine (R05 / PTC-32) and the Phase 1 R07 /
PTC-34 reference-count, topology, scene-dedup and unique tick_owner contract:

    UNINITIALIZED / OPEN_IDLE / SCENE_BOUND / TICKING / READBACK_PENDING /
    FAILED / CLOSING / CLOSED

This is not a second Host. It wraps ``IsaacLabBridge::Host::NativeHost::Instance()``
and never starts a second GameApplication / Atom Host.

Holders (``O3DERenderer``, ``NativeO3DEVisualizer``, test fixtures) take a
lease via :meth:`acquire` / :meth:`acquire_lease`. A later holder must attach
and must never call ``NativeHost.Create`` a second time (A.9). Same-process
``Close()`` then ``acquire()`` / ``Create()`` is forbidden (known
``0xC0000005``); a new session requires a new process.

Fail-closed: once the context enters FAILED (timeout, wrong slot, invalid
state, pin mismatch, descriptor mismatch, step-protocol violation, or a
native error), every business API (tick, submit, poll, copy, read_output,
load_*, create_offscreen_view, update_transforms, ...) keeps raising for
every holder. It never returns an empty image and never "clears the error"
to retry a half-open session. Only idempotent ``close()`` / ``release()``
remain legal.

N02 historical resource-release assertion gap remains OPEN. Shutdown follows
the existing NativeHost.Close order (wait outstanding offscreen callbacks,
Release ISystem, GameApplication::Stop, unload CrySystem) and does not claim
to have closed that gap. A zero exit code is not proof of no leaks.
"""

from __future__ import annotations

import enum
import hashlib
import os
import sys
import threading
import time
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


class ContextHolderKind(enum.Enum):
    """Legal Context holders. Training loops must not acquire/release per step."""

    RENDERER = "renderer"
    VISUALIZER = "visualizer"
    TEST = "test"


class ContextTopology(enum.Enum):
    UNBOUND = "unbound"
    RENDERER_ONLY = "renderer_only"
    VISUALIZER_ONLY = "visualizer_only"
    COEXISTENCE = "coexistence"
    TEST_ONLY = "test_only"


class NativeContextError(RuntimeError):
    """Base error for O3DENativeContext."""


class NativeContextFailedError(NativeContextError):
    """Sticky fail-closed error. Subsequent business APIs keep raising this."""


class NativeContextLease:
    """Per-holder lease. ``close()`` is an alias of idempotent ``release()``."""

    def __init__(
        self,
        context: "O3DENativeContext",
        kind: ContextHolderKind,
        lease_id: int,
    ) -> None:
        self._context = context
        self.kind = kind
        self.lease_id = int(lease_id)
        self._released = False

    @property
    def context(self) -> "O3DENativeContext":
        return self._context

    @property
    def released(self) -> bool:
        return self._released

    def release(self) -> None:
        if self._released:
            return
        self._context.release(lease_id=self.lease_id)
        self._released = True

    def close(self) -> None:
        """Holder close: drop this lease only. The last holder shuts the host."""
        self.release()


class O3DENativeContext:
    """Process-level facade around the singleton NativeHost.

    Use :meth:`acquire` / :meth:`acquire_lease` / :meth:`release`.
    ``close()`` force-shuts the host (idempotent, legal from FAILED) and is
    intended for process teardown or tests; holder objects must call
    ``release()`` / lease ``close()`` so only the last holder runs
    ``NativeHost.Close()``.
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
        self._requested_rhi: Optional[str] = None
        self._fail_reason: Optional[str] = None
        self._expected_capture_id: Optional[int] = None
        self._expected_frame_id: Optional[int] = None
        self._last_poll: Optional[dict[str, Any]] = None
        self._last_copy: Optional[bytes] = None
        self._offscreen_views: set[int] = set()
        self._scene_generation: Optional[int] = None
        self._scene_descriptor_hash: Optional[str] = None
        self._scene_descriptor_kind: Optional[str] = None
        self._mapped_scene_binding: Any = None
        self._mapped_scene_proof: Any = None
        self._native_load_count = 0
        self._native_create_count = 0
        self._n02_gap_open = True
        self._holders: dict[int, ContextHolderKind] = {}
        self._lease_seq = 0
        self._last_lease_id: Optional[int] = None
        self._tick_owner: Optional[ContextHolderKind] = None
        self._step_guard_active = False
        self._physics_step_count = 0
        self._step_pose_submitted = False
        self._step_offscreen_submitted = False
        self._step_owner_ticked = False
        self._step_readback_complete = False
        self._step_display_ticks = 0
        self._step_native_ticks = 0
        # R17: wall-clock around native_module().tick() only. Not GPU time.
        self.tick_ledger: dict[str, Any] = {
            "count": 0,
            "total_native_wall_s": 0.0,
            "last_native_wall_s": None,
            "source": "time.perf_counter around native_module().tick() only",
        }

    # ------------------------------------------------------------------
    # construction / acquire
    # ------------------------------------------------------------------
    @classmethod
    def _normalize_holder(cls, holder: ContextHolderKind | str | None) -> ContextHolderKind:
        if holder is None:
            return ContextHolderKind.TEST
        if isinstance(holder, ContextHolderKind):
            return holder
        key = str(holder).strip().lower()
        for kind in ContextHolderKind:
            if kind.value == key or kind.name.lower() == key:
                return kind
        raise NativeContextError(f"unknown Context holder kind: {holder!r}")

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
        holder: ContextHolderKind | str | None = None,
        rhi: str | None = None,
        multisample_samples: int = 1,
    ) -> "O3DENativeContext":
        engine = Path(engine_path or DEFAULT_ENGINE)
        project = Path(project_path or DEFAULT_PROJECT)
        profile = Path(profile_bin_path or PROFILE_BIN)
        log = str(log_path) if log_path is not None else ""
        kind = cls._normalize_holder(holder)
        with cls._lock:
            inst = cls._instance
            if inst is not None and inst._state == ContextState.CLOSED:
                raise NativeContextError(
                    "same-process Close() then acquire()/Create() is forbidden "
                    "(known 0xC0000005); start a new process for a new session"
                )
            if inst is not None and inst._state not in (ContextState.UNINITIALIZED,):
                if inst._state == ContextState.FAILED:
                    inst._raise_failed()
                if inst._state == ContextState.CLOSING:
                    raise NativeContextError("context is closing; wait for close() to finish")
                inst._attach_locked(engine, project, profile, project_build_path)
                inst._register_holder_locked(kind)
                return inst
            inst = cls()
            # Publish before Create so a failed Create stays sticky (no half-open retry).
            cls._instance = inst
            try:
                inst._open_or_attach_locked(
                    engine=engine,
                    project=project,
                    profile=profile,
                    project_build_path=project_build_path,
                    log_path=log,
                    allow_create_host=allow_create_host,
                    rhi=rhi,
                    multisample_samples=multisample_samples,
                )
            except Exception:
                # If we never opened a host, drop the unpublished-failure instance
                # only when still UNINITIALIZED (allow_create_host=False with no
                # host). Create failures become FAILED and stay sticky.
                if inst._state in (ContextState.UNINITIALIZED,):
                    if cls._instance is inst:
                        cls._instance = None
                raise
            inst._register_holder_locked(kind)
            return inst

    @classmethod
    def acquire_lease(
        cls,
        *,
        engine_path: str | os.PathLike[str] | None = None,
        project_path: str | os.PathLike[str] | None = None,
        profile_bin_path: str | os.PathLike[str] | None = None,
        project_build_path: str = "build/windows",
        log_path: str | os.PathLike[str] | None = None,
        allow_create_host: bool = True,
        holder: ContextHolderKind | str | None = None,
        rhi: str | None = None,
        multisample_samples: int = 1,
    ) -> NativeContextLease:
        ctx = cls.acquire(
            engine_path=engine_path,
            project_path=project_path,
            profile_bin_path=profile_bin_path,
            project_build_path=project_build_path,
            log_path=log_path,
            allow_create_host=allow_create_host,
            holder=holder,
            rhi=rhi,
            multisample_samples=multisample_samples,
        )
        if ctx._last_lease_id is None:
            raise NativeContextError("acquire_lease() did not register a holder")
        return NativeContextLease(ctx, cls._normalize_holder(holder), ctx._last_lease_id)

    @classmethod
    def instance(cls) -> Optional["O3DENativeContext"]:
        return cls._instance

    def _register_holder_locked(self, kind: ContextHolderKind) -> int:
        self._lease_seq += 1
        lease_id = self._lease_seq
        self._holders[lease_id] = kind
        self._last_lease_id = lease_id
        self._refcount = len(self._holders)
        self._refresh_tick_owner_locked()
        return lease_id

    def _refresh_tick_owner_locked(self) -> None:
        kinds = set(self._holders.values())
        if ContextHolderKind.RENDERER in kinds:
            self._tick_owner = ContextHolderKind.RENDERER
        elif ContextHolderKind.VISUALIZER in kinds:
            self._tick_owner = ContextHolderKind.VISUALIZER
        elif ContextHolderKind.TEST in kinds:
            self._tick_owner = ContextHolderKind.TEST
        else:
            self._tick_owner = None

    def _open_or_attach_locked(
        self,
        *,
        engine: Path,
        project: Path,
        profile: Path,
        project_build_path: str,
        log_path: str,
        allow_create_host: bool,
        rhi: str | None = None,
        multisample_samples: int = 1,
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
        self._requested_rhi = str(rhi) if rhi else None
        self._session_id += 1
        if already_open:
            self._created_here = False
            self._state = ContextState.OPEN_IDLE
            if native.scene_ready():
                self._state = ContextState.SCENE_BOUND
                self._scene_generation = int(native.scene_generation())
            return
        if not allow_create_host:
            raise NativeContextError("Host is not open and allow_create_host=False")
        try:
            self._native_create_count += 1
            create_kwargs = dict(
                engine_path=str(engine),
                project_path=str(project),
                profile_bin_path=str(profile),
                project_build_path=project_build_path,
                log_path=log_path,
                multisample_samples=int(multisample_samples),
            )
            if rhi:
                create_kwargs["rhi"] = str(rhi)
            native.create(**create_kwargs)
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

    @property
    def scene_generation(self) -> Optional[int]:
        return self._scene_generation

    @property
    def scene_descriptor_hash(self) -> Optional[str]:
        return self._scene_descriptor_hash

    @property
    def mapped_scene_binding(self) -> Any:
        """Shared mapped-scene binding registered by the holder that loaded it."""
        return self._mapped_scene_binding

    @property
    def mapped_scene_proof(self) -> Any:
        return self._mapped_scene_proof

    def register_mapped_scene_binding(self, binding: Any, proof: Any = None) -> None:
        """Publish the loaded mapped-scene binding for later holders to reuse.

        The first holder (renderer or visualizer) registers after a successful
        ``load_mapped_scene``. A later holder must reuse this object instead of
        re-running ``build_auto_objects()``, which would re-open Host-locked
        ``Cache/pc`` product files. A different descriptor is fail-closed.
        """
        self._require_live()
        if binding is None:
            self._fail("register_mapped_scene_binding requires a binding")
        existing = self._mapped_scene_binding
        if existing is not None and existing is not binding:
            old_desc = getattr(existing, "scene_descriptor", None)
            new_desc = getattr(binding, "scene_descriptor", None)
            if old_desc != new_desc:
                self._fail(
                    "refusing to replace a bound mapped scene binding "
                    "(descriptor mismatch; fail-closed)"
                )
            return
        self._mapped_scene_binding = binding
        if proof is not None:
            self._mapped_scene_proof = proof

    @property
    def native_load_count(self) -> int:
        return self._native_load_count

    @property
    def native_create_count(self) -> int:
        return self._native_create_count

    @property
    def tick_owner(self) -> Optional[ContextHolderKind]:
        return self._tick_owner

    @property
    def topology(self) -> ContextTopology:
        kinds = set(self._holders.values())
        has_r = ContextHolderKind.RENDERER in kinds
        has_v = ContextHolderKind.VISUALIZER in kinds
        if has_r and has_v:
            return ContextTopology.COEXISTENCE
        if has_r:
            return ContextTopology.RENDERER_ONLY
        if has_v:
            return ContextTopology.VISUALIZER_ONLY
        if ContextHolderKind.TEST in kinds:
            return ContextTopology.TEST_ONLY
        return ContextTopology.UNBOUND

    @property
    def holders(self) -> tuple[ContextHolderKind, ...]:
        return tuple(self._holders[k] for k in sorted(self._holders))

    @property
    def physics_step_count(self) -> int:
        return self._physics_step_count

    @property
    def step_pose_submitted(self) -> bool:
        return self._step_pose_submitted

    @property
    def step_offscreen_submitted(self) -> bool:
        return self._step_offscreen_submitted

    @property
    def step_guard_active(self) -> bool:
        return self._step_guard_active

    @property
    def step_native_ticks(self) -> int:
        return self._step_native_ticks

    @property
    def step_display_ticks(self) -> int:
        return self._step_display_ticks

    def is_open(self) -> bool:
        return bool(self._native is not None and self._native.is_open())

    def is_failed(self) -> bool:
        return self._state == ContextState.FAILED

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

    def raise_if_failed(self) -> None:
        """Holders (renderer / visualizer / fixtures) must all observe FAILED."""
        if self._state == ContextState.FAILED:
            self._raise_failed()

    # ------------------------------------------------------------------
    # host lifecycle
    # ------------------------------------------------------------------
    def release(self, lease_id: int | None = None, holder: ContextHolderKind | str | None = None) -> None:
        """Drop one holder. The last holder shuts the host down (idempotent)."""
        with type(self)._lock:
            if self._state == ContextState.CLOSED or (self._refcount <= 0 and not self._holders):
                self._state = ContextState.CLOSED
                self._refcount = 0
                self._holders.clear()
                return
            if lease_id is not None:
                self._holders.pop(int(lease_id), None)
            elif holder is not None:
                kind = type(self)._normalize_holder(holder)
                found = next((lid for lid, k in self._holders.items() if k is kind), None)
                if found is not None:
                    self._holders.pop(found, None)
            elif self._holders:
                last = max(self._holders)
                self._holders.pop(last, None)
            else:
                # Backward-compatible decrement when no lease table is present.
                pass
            self._refcount = len(self._holders)
            self._refresh_tick_owner_locked()
            if self._refcount > 0:
                return
            self._shutdown_locked()

    def close(self) -> None:
        """Idempotent force-close. Legal from FAILED. Repeating close() is safe.

        Holders should prefer :meth:`release` / :class:`NativeContextLease`.close
        so that only the last holder runs NativeHost.Close().
        """
        with type(self)._lock:
            if self._state == ContextState.CLOSED:
                return
            self._holders.clear()
            self._refcount = 0
            self._tick_owner = None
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
        self._mapped_scene_binding = None
        self._mapped_scene_proof = None
        self._last_poll = None
        self._last_copy = None
        self._step_guard_active = False
        self._state = ContextState.CLOSED
        # Keep _fail_reason for audit until this object is discarded / replaced.
        if type(self)._instance is self:
            # Leave the closed instance in place. Subsequent same-process
            # acquire()/Create() is forbidden (known 0xC0000005).
            pass

    # ------------------------------------------------------------------
    # tick ownership / physics-step accounting
    # ------------------------------------------------------------------
    def begin_step(self) -> int:
        """Start a guarded Lab physics step.

        While the guard is active, at most one pose submit and one offscreen
        submit are allowed. Extra viewport ticks may only happen after this
        step's readback completes, and must not change locked offscreen
        attachments.
        """
        self._require_live(allow_pending=True)
        if self._state == ContextState.READBACK_PENDING:
            self._fail("begin_step() is illegal while an offscreen readback is pending")
        self._physics_step_count += 1
        self._step_guard_active = True
        self._step_pose_submitted = False
        self._step_offscreen_submitted = False
        self._step_owner_ticked = False
        self._step_readback_complete = False
        self._step_display_ticks = 0
        self._step_native_ticks = 0
        return self._physics_step_count

    def tick(self) -> None:
        self._require_live(allow_pending=True)
        previous = self._state
        self._state = ContextState.TICKING
        tick_t0 = time.perf_counter()
        try:
            self.native_module().tick()
        except Exception as exc:  # noqa: BLE001
            self._fail(f"tick failed: {type(exc).__name__}: {exc}")
        tick_wall_s = time.perf_counter() - tick_t0
        self.tick_ledger["count"] = int(self.tick_ledger.get("count") or 0) + 1
        self.tick_ledger["last_native_wall_s"] = float(tick_wall_s)
        self.tick_ledger["total_native_wall_s"] = float(self.tick_ledger.get("total_native_wall_s") or 0.0) + float(tick_wall_s)
        self._step_native_ticks += 1
        self._step_owner_ticked = True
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

    def tick_if_idle(self) -> bool:
        """Visualizer / idle pump. Returns True if a native Tick actually ran.

        Coexistence: the renderer is the unique tick_owner. If this physics
        step has already been pumped (or a readback is pending), this is a
        no-op. After the step's readback completes, a display Tick is
        allowed but must not submit a new pose or offscreen capture.
        """
        self._require_live(allow_pending=True)
        if self._state == ContextState.READBACK_PENDING:
            return False
        if (
            self._tick_owner is ContextHolderKind.RENDERER
            and not self._step_readback_complete
            and (self._step_offscreen_submitted or self._step_owner_ticked)
        ):
            return False
        self.tick()
        self._step_display_ticks += 1
        return True

    # ------------------------------------------------------------------
    # scene
    # ------------------------------------------------------------------
    @staticmethod
    def hash_scene_descriptor(descriptor: str, *, kind: str = "mapped") -> str:
        payload = f"{kind}\n{descriptor}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _bind_or_load_scene(self, *, kind: str, descriptor: str, loader) -> int:
        self._require_live()
        digest = self.hash_scene_descriptor(descriptor, kind=kind)
        if self._scene_descriptor_hash is not None:
            if digest == self._scene_descriptor_hash:
                generation = self._scene_generation
                if generation is None and self.native_module().scene_ready():
                    generation = int(self.native_module().scene_generation())
                    self._scene_generation = generation
                if generation is None:
                    self._fail("scene already bound but scene_generation is missing")
                return int(generation)
            self._fail(
                "scene descriptor mismatch (fail-closed): refusing to Load over "
                f"existing generation={self._scene_generation} "
                f"kind={self._scene_descriptor_kind} hash={self._scene_descriptor_hash} "
                f"requested_kind={kind} requested_hash={digest}"
            )
        try:
            result = loader()
        except Exception as exc:  # noqa: BLE001
            self._fail(f"{kind} load failed: {type(exc).__name__}: {exc}")
        self._native_load_count += 1
        if result is None:
            generation = int(self.native_module().scene_generation())
        else:
            generation = int(result)
        self._scene_generation = generation
        self._scene_descriptor_hash = digest
        self._scene_descriptor_kind = kind
        self._state = ContextState.SCENE_BOUND
        return generation

    def load_min_scene(self) -> int:
        return self._bind_or_load_scene(
            kind="min_scene",
            descriptor="",
            loader=lambda: self.native_module().load_min_scene(),
        )

    def load_mapped_scene(self, descriptor: str) -> int:
        text = str(descriptor)
        return self._bind_or_load_scene(
            kind="mapped",
            descriptor=text,
            loader=lambda: self.native_module().load_mapped_scene(text),
        )

    def get_mapped_materials(self) -> dict:
        """Return parsed material property readback for the loaded mapped scene.

        Raises RuntimeError when the host is not open or no mapped scene is
        loaded. Never returns an empty dict as success. Does not open a Host.
        """
        import json as _json

        if self._state == ContextState.FAILED:
            self._raise_failed()
        if self._state in (ContextState.UNINITIALIZED, ContextState.CLOSING, ContextState.CLOSED) or not self.is_open():
            raise RuntimeError("NativeHost is not open.")
        if self._state == ContextState.OPEN_IDLE or self._scene_descriptor_kind is None:
            raise RuntimeError("No native mapped scene is loaded.")
        self._require_live(allow_pending=True)
        try:
            raw = self.native_module().get_mapped_materials()
        except Exception as exc:  # noqa: BLE001
            self._fail(f"get_mapped_materials failed: {type(exc).__name__}: {exc}")
        if raw is None:
            self._fail("get_mapped_materials returned empty success; refusing to treat an empty object as loaded")
        if isinstance(raw, (bytes, bytearray)):
            text = raw.decode("utf-8")
        elif isinstance(raw, str):
            text = raw
        elif isinstance(raw, dict):
            if not raw:
                self._fail("get_mapped_materials returned an empty dict; refusing to treat it as success")
            return raw
        else:
            self._fail(f"get_mapped_materials returned unexpected type {type(raw).__name__}")
        if not text.strip() or text.strip() == "{}":
            self._fail("get_mapped_materials returned empty JSON; refusing to treat an empty object as success")
        try:
            data = _json.loads(text)
        except Exception as exc:  # noqa: BLE001
            self._fail(f"get_mapped_materials returned invalid JSON: {exc}")
        if not isinstance(data, dict) or not data:
            self._fail("get_mapped_materials returned empty JSON; refusing to treat an empty object as success")
        return data



    def apply_task_lighting(self, descriptor: str) -> None:
        """Apply IsaacLabEmpty sky / IBL / Sun from a JSON lighting descriptor."""
        if self._state == ContextState.FAILED:
            self._raise_failed()
        if self._state in (ContextState.UNINITIALIZED, ContextState.CLOSING, ContextState.CLOSED) or not self.is_open():
            raise RuntimeError("NativeHost is not open.")
        native = self.native_module()
        if not hasattr(native, "apply_task_lighting"):
            self._fail("NativeHost has no apply_task_lighting; rebuild IsaacLabBridge.NativeHost")
        try:
            native.apply_task_lighting(str(descriptor))
        except Exception as exc:  # noqa: BLE001
            self._fail(f"apply_task_lighting failed: {type(exc).__name__}: {exc}")

    def get_task_lighting(self) -> dict:
        """Return live Global Sky / IBL / Sun readback."""
        import json as _json

        if self._state == ContextState.FAILED:
            self._raise_failed()
        if self._state in (ContextState.UNINITIALIZED, ContextState.CLOSING, ContextState.CLOSED) or not self.is_open():
            raise RuntimeError("NativeHost is not open.")
        native = self.native_module()
        if not hasattr(native, "get_task_lighting"):
            self._fail("NativeHost has no get_task_lighting; rebuild IsaacLabBridge.NativeHost")
        try:
            raw = native.get_task_lighting()
        except Exception as exc:  # noqa: BLE001
            self._fail(f"get_task_lighting failed: {type(exc).__name__}: {exc}")
        if isinstance(raw, str):
            data = _json.loads(raw)
        elif isinstance(raw, dict):
            data = raw
        else:
            self._fail(f"get_task_lighting returned unexpected type {type(raw).__name__}")
        if not isinstance(data, dict) or not data:
            self._fail("get_task_lighting returned empty JSON")
        return data

    def upload_and_bind_mapped_material_texture(
        self,
        path: str,
        visual_index: int,
        slot: str,
        texture_slot: str,
        pixels,
    ) -> None:
        """PTC-74: upload uint8 HxWxC (or HxW) pixels and bind to a mapped material texture slot.

        Frozen product name: ``upload_and_bind_mapped_material_texture``.
        Supported ``texture_slot`` values: ``base_color``, ``roughness``.
        This is a separate runtime capability — not an official VisualMaterial channel.
        Must be called on the Host thread with Host open and a mapped scene loaded.
        Fail-closed (raises) on closed Host, invalid entity/slot, empty pixels, or unsupported slot.
        """
        if not self.is_open():
            self._fail(
                "upload_and_bind_mapped_material_texture requires an open NativeHost "
                "(Host not open; native counters are KEY_ABSENT until Create)"
            )
        native = self.native_module()
        if not hasattr(native, "upload_and_bind_mapped_material_texture"):
            self._fail(
                "Native Host is missing upload_and_bind_mapped_material_texture; "
                "refusing to pretend the texture upload succeeded"
            )
        try:
            native.upload_and_bind_mapped_material_texture(
                str(path),
                int(visual_index),
                str(slot),
                str(texture_slot),
                pixels,
            )
        except Exception as exc:  # noqa: BLE001 — surface native fail-closed errors
            self._fail(f"upload_and_bind_mapped_material_texture failed: {type(exc).__name__}: {exc}")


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

    def create_offscreen_tiled_view(
        self,
        view_id: int,
        tile_width: int,
        tile_height: int,
        tile_count: int,
        cols: int = 0,
        rows: int = 0,
        pipeline_template: str | None = None,
    ) -> None:
        """Create one atlas offscreen pipeline with N tile Views (product tiled path)."""
        self._require_live()
        try:
            native = self.native_module()
            create = getattr(native, "create_offscreen_tiled_view", None)
            if not callable(create):
                self._fail("native module lacks create_offscreen_tiled_view")
            kwargs: dict[str, Any] = {
                "view_id": int(view_id),
                "tile_width": int(tile_width),
                "tile_height": int(tile_height),
                "tile_count": int(tile_count),
            }
            if int(cols) > 0:
                kwargs["cols"] = int(cols)
            if int(rows) > 0:
                kwargs["rows"] = int(rows)
            if pipeline_template:
                kwargs["pipeline_template"] = str(pipeline_template)
            create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            self._fail(f"create_offscreen_tiled_view failed: {type(exc).__name__}: {exc}")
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

    def update_transforms(self, *args: Any, **kwargs: Any) -> Any:
        """Submit one pose batch. Guarded steps allow this at most once."""
        self._require_live()
        if self._step_guard_active and self._step_pose_submitted:
            self._fail("pose submit already performed for this physics step")
        try:
            receipt = self.native_module().update_transforms(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            self._fail(f"update_transforms failed: {type(exc).__name__}: {exc}")
        if self._step_guard_active:
            self._step_pose_submitted = True
        return receipt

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
        if self._step_guard_active and self._step_offscreen_submitted:
            self._fail("offscreen submit already performed for this physics step")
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
        if self._step_guard_active:
            self._step_offscreen_submitted = True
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
            self._step_readback_complete = True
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
    "ContextHolderKind",
    "ContextTopology",
    "NativeContextError",
    "NativeContextFailedError",
    "NativeContextLease",
    "O3DENativeContext",
]
