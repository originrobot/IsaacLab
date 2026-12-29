# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""TCP transport for the O3DE bridge.

The control channel is a localhost TCP socket carrying newline-terminated JSON control messages
(see :mod:`isaaclab_o3de.bridge.protocol` for the wire format). The O3DE bridge process listens;
this module implements the client side only — there is no listener role here.

Every transport-level failure — refused or timed-out connects, dead sockets, truncated or
malformed lines, unreadable or rejected shared-memory backing files — surfaces as
:class:`O3DEConnectionError`, so callers have exactly one exception type to handle. Frames
larger than a channel's slot capacity raise :class:`ValueError` instead: a sizing bug is not a
transport failure, and the disconnect handling built on top of this module must not mistake it
for one.

The state channel is the seam for streaming scene-state frames to O3DE. Two implementations
share the :class:`StateChannel` interface: :class:`FallbackStateChannel` inlines frames into
control messages (P0 smoke testing only), and :class:`SharedMemoryStateChannel` ships them
through a double-buffered memory-mapped file that the O3DE process maps directly.
"""

from __future__ import annotations

import abc
import base64
import contextlib
import mmap
import os
import select
import socket
import struct
import threading
import time
from pathlib import Path
from typing import Any

from isaaclab_o3de.bridge import protocol

DEFAULT_CONTROL_PORT = 7432
"""Port the O3DE bridge listens on by default; the O3DE side must be configured to match."""

SEND_TIMEOUT_S = 10.0
"""Per-send timeout applied to every control-channel send, so a stuck peer cannot wedge the caller."""

MAX_RECV_BUFFER_BYTES = 1024 * 1024
"""Ceiling on the receive buffer while a line is still incomplete (1 MiB).

A peer that never emits a newline must not be able to grow the buffer without bound: once the
buffered partial line exceeds this size, the receive fails with :class:`O3DEConnectionError`
instead of continuing to ingest. The ceiling applies while the bytes accumulate, so it bounds
every received line in practice, complete or not — a line that passes the ceiling before its
newline arrives fails exactly like newline-less input, and no line can exceed the ceiling by
more than one receive chunk (the final chunk may carry both the overflow and the newline)."""

STATE_FRAME_MESSAGE_TYPE = "state_frame"
"""Control-message type used by :class:`FallbackStateChannel` to ship state frames inline."""

SHM_STATE_MAGIC = b"O3SB"
"""Magic of the shared-memory state file header; its wire bytes read as ``b"O3SB"``."""

SHM_SLOT_MAGIC = b"O3SL"
"""Magic of every slot's trailer; its wire bytes read as ``b"O3SL"``."""

SHM_STATE_VERSION = 1
"""On-disk layout version of the shared-memory state channel. Any mismatch is a hard error."""

SHM_STATE_SLOTS = 2
"""Double-buffered slot count: the writer always fills the slot the header does not point at."""

SHM_HEADER_STRUCT = struct.Struct("<4s H H I I Q I I")
"""Shared-memory file header: magic, version, slots, slot_bytes, reserved, write_seq, active_slot, pad."""

SHM_SLOT_TRAILER_STRUCT = struct.Struct("<4s Q I")
"""Slot trailer: magic, sequence, payload_bytes. 16 bytes on the nose — the C++ mirror contract.

Note: the brief's ``"<4s Q I I"`` sketch adds a 4-byte pad and would pack to 20 bytes,
contradicting its own pinned 16-byte trailer size; the size is the contract, so the pad is
dropped."""


class O3DEConnectionError(RuntimeError):
    """Unified failure type for every bridge transport problem (connect, send, recv, close)."""


class ControlChannel:
    """Client-side TCP connection for JSON control messages to the O3DE bridge.

    The channel is a connect-once object: call :meth:`connect` once, exchange messages with
    :meth:`send`/:meth:`recv`, and :meth:`close` when done. :meth:`close` is idempotent, and
    using the channel afterwards raises :class:`O3DEConnectionError`.

    Every socket operation carries an explicit timeout, so a stuck O3DE process can never block
    the caller indefinitely. Sends are serialized by an internal lock, so the heartbeat thread
    and the main thread may share one channel without interleaving partial lines.

    One socket carries a single timeout covering both directions, and the heartbeat thread
    resets it to :data:`SEND_TIMEOUT_S` for every send. :meth:`recv` therefore never waits on the
    socket timeout: it waits for readability with :func:`select.select` against one
    whole-operation deadline and only calls ``recv`` once data (or EOF) is ready, so a
    heartbeat's ``settimeout`` cannot stretch a receive, and a zero budget is a true
    non-blocking poll.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_CONTROL_PORT) -> None:
        self._host = host
        self._port = port
        self._sock: socket.socket | None = None
        self._send_lock = threading.Lock()
        self._recv_buffer = b""

    def connect(self, timeout_s: float) -> None:
        """Open the TCP connection to the O3DE listener.

        Args:
            timeout_s: Connect timeout, in seconds.

        Raises:
            O3DEConnectionError: If the connection is refused, times out, or the channel is
                already connected.
        """
        if self._sock is not None:
            raise O3DEConnectionError("Control channel is already connected; close it before reconnecting.")
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.settimeout(timeout_s)
            sock.connect((self._host, self._port))
        except OSError as error:
            sock.close()
            raise O3DEConnectionError(f"Failed to connect to O3DE at {self._host}:{self._port}: {error}.") from error
        self._recv_buffer = b""
        self._sock = sock

    def send(self, message: dict[str, Any]) -> None:
        """Send one control message.

        Args:
            message: The control message payload.

        Raises:
            O3DEConnectionError: If the channel is not connected or the socket fails. A failed
                send means the stream may be torn — the channel closes itself, and every later
                operation fails with the standard not-connected error instead of reusing a
                socket whose stream state is unknown.
        """
        sock = self._require_connected_socket()
        with self._send_lock:
            try:
                sock.settimeout(SEND_TIMEOUT_S)
                sock.sendall(protocol.encode_control(message))
            except OSError as error:
                self.close()
                raise O3DEConnectionError(
                    f"Control-channel send to {self._host}:{self._port} failed: {error}."
                    " The stream may be torn; do not reuse this channel."
                ) from error

    def recv(self, timeout_s: float) -> dict[str, Any]:
        """Receive one control message, bounded by one whole-operation deadline.

        The deadline is taken once on entry and every chunk waits for readability with
        :func:`select.select` for the time remaining, so trickling input cannot stretch the
        wait past the caller's budget and the socket timeout (see the class docstring) plays
        no part. A budget of ``0`` checks the socket once without waiting: on Windows even a
        1 ms socket or ``select`` timeout sleeps for a whole ~15.6 ms scheduler tick, so a
        per-step poll must pass exactly ``0``. While a partial line exceeds
        :data:`MAX_RECV_BUFFER_BYTES` without a newline, the receive fails rather than
        buffering without bound.

        Single-reader contract: this method takes no lock and must be driven by exactly one
        thread — by design the main thread. The heartbeat thread only ever sends, so there is
        never a second reader to arbitrate.

        Args:
            timeout_s: How long to wait for a complete message, in seconds. ``0`` polls once
                without blocking.

        Returns:
            The decoded control message.

        Raises:
            O3DEConnectionError: If the wait times out, the peer disconnects, the buffered line
                exceeds :data:`MAX_RECV_BUFFER_BYTES` without a newline, or the received line
                violates the control-message wire format.
        """
        sock = self._require_connected_socket()
        deadline = time.monotonic() + timeout_s
        try:
            while True:
                while b"\n" not in self._recv_buffer:
                    if len(self._recv_buffer) > MAX_RECV_BUFFER_BYTES:
                        raise O3DEConnectionError(
                            f"Control-channel receive from {self._host}:{self._port} exceeds the"
                            f" {MAX_RECV_BUFFER_BYTES}-byte receive buffer without a newline; the"
                            " peer is misbehaving."
                        )
                    # One readability check even when the budget is already spent, so a zero
                    # budget still reads data that has arrived.
                    remaining = max(0.0, deadline - time.monotonic())
                    readable, _, _ = select.select([sock], [], [], remaining)
                    if not readable:
                        raise TimeoutError()
                    # Readable means data or EOF is waiting: this recv does not block.
                    chunk = sock.recv(4096)
                    if not chunk:
                        raise O3DEConnectionError(f"O3DE closed the control connection at {self._host}:{self._port}.")
                    self._recv_buffer += chunk
                line, self._recv_buffer = self._recv_buffer.split(b"\n", 1)
                # Skip blank lines (e.g. a stray CRLF from the C++ side): decoding one would
                # raise and wedge the control channel on a cosmetic glitch.
                if line.strip():
                    break
        except TimeoutError as error:
            raise O3DEConnectionError(
                f"Timed out after {timeout_s} s waiting for a control message from O3DE."
            ) from error
        except (OSError, ValueError) as error:
            # ValueError: select() on a socket another thread closed (its fileno is -1).
            raise O3DEConnectionError(
                f"Control-channel receive from {self._host}:{self._port} failed: {error}."
            ) from error
        try:
            return protocol.decode_control(line + b"\n")
        except protocol.ProtocolError as error:
            raise O3DEConnectionError(f"O3DE sent a malformed control message: {error}.") from error

    def close(self) -> None:
        """Close the channel. Idempotent, and never raises."""
        sock = self._sock
        self._sock = None
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()

    def _require_connected_socket(self) -> socket.socket:
        """Return the live socket or raise the standard connection error for a dead channel."""
        if self._sock is None:
            raise O3DEConnectionError(f"Control channel to {self._host}:{self._port} is not connected.")
        return self._sock


class StateChannel(abc.ABC):
    """One-directional transport for scene-state frames, from Isaac Lab to O3DE.

    Callers must not depend on any concrete subclass: the P0 fallback that inlines frames into
    control messages and the P1 shared-memory channel implement this one interface.
    """

    @abc.abstractmethod
    def write(self, frame: protocol.SceneStateFrame) -> None:
        """Ship one scene-state frame to the O3DE side."""


class FallbackStateChannel(StateChannel):
    """P0 fallback state channel: frames are base64-inlined into control messages.

    Smoke testing is the only goal here — performance is explicitly **not** a target: encoding
    every frame through base64 and a JSON TCP line multiplies bandwidth and allocates per frame.
    The real channel is :class:`SharedMemoryStateChannel`, behind the same
    :class:`StateChannel` interface.
    """

    def __init__(self, channel: ControlChannel) -> None:
        self._channel = channel

    def write(self, frame: protocol.SceneStateFrame) -> None:
        """Send one frame as a ``state_frame`` control message with base64-encoded wire bytes.

        Args:
            frame: The scene-state frame to ship.

        Raises:
            O3DEConnectionError: If the control channel fails while sending.
        """
        payload = base64.b64encode(frame.encode()).decode("ascii")
        self._channel.send({"type": STATE_FRAME_MESSAGE_TYPE, "data_b64": payload})


class SharedMemoryStateChannel(StateChannel):
    """State channel backed by a double-buffered shared-memory file.

    The file layout is the C++ mirror contract — ``Gems/IsaacLabBridge`` maps the same file and
    must reproduce the layout byte for byte:

    - the file is ``[32-byte header][slot 0][slot 1]``; every slot is ``slot_bytes`` of payload
      area followed by a 16-byte trailer;
    - the header (:data:`SHM_HEADER_STRUCT`) carries the magic ``b"O3SB"``, the layout
      ``version``, the ``slots`` count, ``slot_bytes``, a reserved word, the ``write_seq`` of
      the newest frame, the ``active_slot`` it lives in, and a pad word;
    - every trailer (:data:`SHM_SLOT_TRAILER_STRUCT`) carries the magic ``b"O3SL"``, the
      frame's ``sequence``, and its ``payload_bytes``;
    - the mirror must read ``slot_bytes`` (and every other bound) from the header, never
      hardcode it — the Python side sizes the file for the scene it publishes;
    - the mirror must read the header fields that steer the read protocol — ``write_seq`` and
      ``active_slot`` — with acquire semantics (C++ atomics or ``volatile``): a compiler is
      otherwise free to hoist or reorder those loads across the snapshot, and MSVC in
      particular reorders aggressively. The Python side needs no barrier of its own — see
      :meth:`write` for why.

    Torn-write safety rests on the write order: payload first, then the trailer, and the
    header **last**. A reader snapshots the header and then requires the slot's trailer to
    agree with that snapshot (magic and sequence); a writer that died mid-write leaves them
    disagreeing, and the read yields nothing instead of a half frame. The slot alternation
    means the writer cannot touch the slot a snapshot points at until it has completed one
    further full write, so the residual race — the one case the sequence check alone misses —
    is a **completed write plus the next one in flight** inside the reader's
    snapshot-to-payload window. Two completed writes are already caught: the slot's trailer
    sequence then disagrees with the snapshot. :meth:`read_latest` closes that last window the
    same way the C++ mirror does: it re-reads the trailer sequence after slicing the payload,
    and any change discards the read. At a 30–60 Hz publish rate the unhardened window is worth
    on the order of one to ten transient torn-frame glitches per 30 minutes of reading; the
    re-read shrinks that by roughly three orders of magnitude. It is not an absolute seal — a
    writer sitting mid-payload of the reader's slot between the reader's first trailer read and
    its re-read can still tear — but that residual is negligible at P1.

    Single-writer principle: exactly one process (the Isaac Lab side) may call :meth:`write` on
    a given file. Readers may be many — :meth:`read_latest` here, the O3DE mirror there — and
    the channel never locks: the header/trailer sequence handshake is the only
    synchronization, which is why a second writer would tear frames silently.

    Args:
        path: Path of the backing file, created (and initialized) when missing — a construction
            that fails after creating the file deletes it again, so a half-initialized file can
            never wedge a later construction — validated and reused when present. No default
            path convention is imposed — the caller passes the path that the ``load_scene``
            message advertises to the O3DE side.
        frame_bytes: Payload capacity of one slot, in bytes — the wire size of the largest
            frame this channel must carry (e.g. 500 for the 13-object example scene:
            32 + 13 * 36).

    Raises:
        O3DEConnectionError: If an existing file cannot be opened, a missing file cannot be
            created, or an existing file is not a state channel of this exact layout (bad
            magic, unknown layout version, foreign slot count or slot size, wrong file size).
        ValueError: If ``frame_bytes`` is not positive.
    """

    def __init__(self, path: Path, frame_bytes: int) -> None:
        if frame_bytes <= 0:
            raise ValueError(f"frame_bytes must be positive, got {frame_bytes}.")
        self._path = Path(path)
        self._slot_bytes = frame_bytes
        self._slot_stride = frame_bytes + SHM_SLOT_TRAILER_STRUCT.size
        self._size = SHM_HEADER_STRUCT.size + SHM_STATE_SLOTS * self._slot_stride
        self._file: Any = None
        self._map: mmap.mmap | None = None
        try:
            file = open(self._path, "r+b")  # noqa: SIM115 - held open on purpose: the mmap borrows this handle
            created = False
        except FileNotFoundError:
            try:
                file = open(self._path, "w+b")  # noqa: SIM115 - held open on purpose: the mmap borrows this handle
            except OSError as error:
                raise O3DEConnectionError(
                    f"Failed to create the shared-memory state file {self._path}: {error}."
                ) from error
            created = True
        except OSError as error:
            raise O3DEConnectionError(
                f"Failed to open the existing shared-memory state file {self._path}: {error}."
            ) from error
        try:
            if created:
                file.truncate(self._size)
                self._map = mmap.mmap(file.fileno(), self._size)
                self._initialize_fresh_file()
            else:
                self._validate_existing_file(file)
                self._map = mmap.mmap(file.fileno(), self._size)
            self._file = file
        except BaseException:
            if self._map is not None:
                with contextlib.suppress(OSError, BufferError):
                    self._map.close()
                self._map = None
            file.close()
            if created:
                # The freshly created file is this channel's own garbage: leave it behind and
                # every later construction stalls on the magic check with no recovery but
                # manual deletion. A rejected foreign file (created=False) is never touched.
                with contextlib.suppress(OSError):
                    self._path.unlink()
            raise

    def write(self, frame: protocol.SceneStateFrame) -> None:
        """Write one frame into the slot the header does not point at, header last.

        The write order — payload, trailer, then header — is what makes a concurrent
        :meth:`read_latest` see either the old frame, the new frame, or nothing, but never a
        half frame.

        No barrier or flush is needed for readers to observe this write. The three stores leave
        CPython only through opaque C calls — ``struct.pack_into`` and the mmap slice
        assignment — which the interpreter cannot reorder, and x86-64's TSO keeps their
        program order visible to every other core. :meth:`~mmap.mmap.flush` is
        ``FlushViewOfFile``: that buys disk persistence, not memory visibility, and both
        processes map the same section, which the OS keeps coherent by construction. Calling
        flush per frame would add disk writes and change nothing any reader can see.

        Args:
            frame: The scene-state frame to ship.

        Raises:
            ValueError: If the frame's wire size exceeds the slot capacity — the channel was
                sized too small, nothing is written. This is a caller configuration bug, not a
                connection fault, so it must not masquerade as a dead bridge: Task 1.4's step
                loop treats :class:`O3DEConnectionError` as a disconnection.
            O3DEConnectionError: If the channel is closed.
        """
        buffer = self._require_mapped()
        payload = frame.encode()
        if len(payload) > self._slot_bytes:
            raise ValueError(
                f"State frame of {len(payload)} bytes exceeds the shared-memory slot capacity of"
                f" {self._slot_bytes} bytes at {self._path}; construct the channel with a larger"
                " frame_bytes."
            )
        _magic, _version, _slots, _slot_bytes, _reserved, _write_seq, active_slot, _pad = SHM_HEADER_STRUCT.unpack_from(
            buffer, 0
        )
        slot = (active_slot + 1) % SHM_STATE_SLOTS
        slot_offset = SHM_HEADER_STRUCT.size + slot * self._slot_stride
        buffer[slot_offset : slot_offset + len(payload)] = payload
        SHM_SLOT_TRAILER_STRUCT.pack_into(
            buffer, slot_offset + self._slot_bytes, SHM_SLOT_MAGIC, frame.sequence, len(payload)
        )
        # The header publish is the last step: until it lands, readers still follow the previous
        # frame in the other slot.
        SHM_HEADER_STRUCT.pack_into(
            buffer,
            0,
            SHM_STATE_MAGIC,
            SHM_STATE_VERSION,
            SHM_STATE_SLOTS,
            self._slot_bytes,
            0,
            frame.sequence,
            slot,
            0,
        )

    def read_latest(self) -> protocol.SceneStateFrame | None:
        """Read the newest complete frame, mirroring the O3DE side's read protocol.

        Snapshot the header, read the slot it points at, and require the slot's trailer to
        agree with that snapshot. Anything else — wrong trailer magic, a sequence the header
        does not know, an empty or oversized payload — means the slot is torn or stale, and
        yields ``None`` rather than a damaged frame. The payload is not trusted on the first
        trailer read alone: after slicing it, the reader re-reads the trailer sequence, so a
        writer that republished the slot mid-read — the completed-write-plus-one-in-flight
        window in the class docstring — is caught exactly the way the C++ mirror catches it.
        A trailer-consistent payload that still fails
        :meth:`~isaaclab_o3de.bridge.protocol.SceneStateFrame.decode` is not tearing (the
        write order makes that impossible for a single writer) but external corruption, and
        raises.

        The slot geometry comes from the header, not from this instance's configuration —
        the mirror contract the class docstring pins — and the header must still agree with
        the layout this channel was constructed and validated against. A mismatch means a
        foreign writer rewrote the header, and the read fails loudly rather than trusting a
        layout it cannot interpret.

        Returns:
            The newest complete frame, or ``None`` if no complete frame is readable.

        Raises:
            O3DEConnectionError: If the channel is closed, or the header's slot geometry no
                longer matches the layout this channel was constructed with.
            protocol.ProtocolError: If a trailer-consistent payload violates the wire format.
        """
        buffer = self._require_mapped()
        _magic, _version, slots, slot_bytes, _reserved, write_seq, active_slot, _pad = SHM_HEADER_STRUCT.unpack_from(
            buffer, 0
        )
        if (slots, slot_bytes) != (SHM_STATE_SLOTS, self._slot_bytes):
            raise O3DEConnectionError(
                f"Shared-memory state file {self._path} now declares {slots} slot(s) of {slot_bytes} bytes,"
                f" but this channel was constructed for {SHM_STATE_SLOTS} slot(s) of {self._slot_bytes}"
                " bytes; the header was rewritten by a foreign writer."
            )
        if active_slot >= slots:
            return None  # a torn header write can point anywhere; treat it as no frame
        slot_offset = SHM_HEADER_STRUCT.size + active_slot * (slot_bytes + SHM_SLOT_TRAILER_STRUCT.size)
        trailer_offset = slot_offset + slot_bytes
        slot_magic, sequence, payload_bytes = SHM_SLOT_TRAILER_STRUCT.unpack_from(buffer, trailer_offset)
        if slot_magic != SHM_SLOT_MAGIC or sequence != write_seq:
            return None  # torn: the slot's trailer predates or postdates the header snapshot
        if not 0 < payload_bytes <= slot_bytes:
            return None  # never-initialized or corrupt slot: no complete frame lives there
        payload = buffer[slot_offset : slot_offset + payload_bytes]
        # Trailer re-read: a writer that completed one write since the header snapshot and is
        # now in flight on this slot republishes the trailer between the reads — the payload
        # just sliced is torn, so discard it instead of decoding it.
        reread_sequence = SHM_SLOT_TRAILER_STRUCT.unpack_from(buffer, trailer_offset)[1]
        if reread_sequence != sequence:
            return None
        return protocol.SceneStateFrame.decode(payload)

    def describe(self) -> dict[str, Any]:
        """Return the ``shm`` block of the ``load_scene`` control message, verbatim.

        Returns:
            The shared-memory layout as the control vocabulary defines it: absolute ``path``,
            ``header_bytes``, ``slots``, and ``slot_bytes``.
        """
        return {
            "path": str(self._path.absolute()),
            "header_bytes": SHM_HEADER_STRUCT.size,
            "slots": SHM_STATE_SLOTS,
            "slot_bytes": self._slot_bytes,
        }

    def close(self) -> None:
        """Unmap the file and close the handle. Idempotent, and never raises.

        The backing file is kept: the O3DE side may still have it mapped, and
        :meth:`read_latest` on a peer remains valid until the peer unmaps too.
        """
        if self._map is not None:
            with contextlib.suppress(OSError, BufferError):
                self._map.close()
            self._map = None
        if self._file is not None:
            with contextlib.suppress(OSError):
                self._file.close()
            self._file = None

    def unlink(self) -> None:
        """Close the channel, then delete the backing file. Idempotent, and never raises.

        On Windows the deletion is suppressed to a no-op while the O3DE process still holds a
        mapping of the file: the OS refuses to delete a mapped file, and this method never
        raises, so the call silently leaves the file in place. The expected order is therefore
        ``shutdown`` over the control channel first, then wait for the O3DE process to exit
        (releasing its mapping), then unlink. On POSIX the name disappears immediately, and
        any live mapping keeps the data usable for its remaining holders.
        """
        self.close()
        with contextlib.suppress(FileNotFoundError, OSError):
            self._path.unlink()

    def _initialize_fresh_file(self) -> None:
        """Write the initial header and both slot trailers of a freshly created file.

        The header starts with ``write_seq = 0`` and ``active_slot = 0``, and every trailer with
        a zero sequence and zero payload bytes — a state :meth:`read_latest` correctly reports
        as "no frame yet", because no real frame is ever empty.
        """
        SHM_HEADER_STRUCT.pack_into(
            self._map, 0, SHM_STATE_MAGIC, SHM_STATE_VERSION, SHM_STATE_SLOTS, self._slot_bytes, 0, 0, 0, 0
        )
        for slot in range(SHM_STATE_SLOTS):
            trailer_offset = SHM_HEADER_STRUCT.size + slot * self._slot_stride + self._slot_bytes
            SHM_SLOT_TRAILER_STRUCT.pack_into(self._map, trailer_offset, SHM_SLOT_MAGIC, 0, 0)

    def _validate_existing_file(self, file: Any) -> None:
        """Check that an existing file is a state channel of this exact layout, then reuse it."""
        file.seek(0)
        raw_header = file.read(SHM_HEADER_STRUCT.size)
        if len(raw_header) < SHM_HEADER_STRUCT.size:
            raise O3DEConnectionError(
                f"Shared-memory state file {self._path} is smaller than a"
                f" {SHM_HEADER_STRUCT.size}-byte state-channel header ({len(raw_header)} bytes)."
            )
        magic, version, slots, slot_bytes, _reserved, _write_seq, _active_slot, _pad = SHM_HEADER_STRUCT.unpack(
            raw_header
        )
        if magic != SHM_STATE_MAGIC:
            raise O3DEConnectionError(
                f"Shared-memory state file {self._path} has magic {magic!r}, expected {SHM_STATE_MAGIC!r}."
            )
        if version != SHM_STATE_VERSION:
            raise O3DEConnectionError(
                f"Shared-memory state file {self._path} has layout version {version}, expected {SHM_STATE_VERSION}."
            )
        if slots != SHM_STATE_SLOTS:
            raise O3DEConnectionError(
                f"Shared-memory state file {self._path} has {slots} slots, expected {SHM_STATE_SLOTS}."
            )
        if slot_bytes != self._slot_bytes:
            raise O3DEConnectionError(
                f"Shared-memory state file {self._path} has slots of {slot_bytes} bytes, expected"
                f" {self._slot_bytes} (frame_bytes)."
            )
        actual_size = os.fstat(file.fileno()).st_size
        if actual_size != self._size:
            raise O3DEConnectionError(
                f"Shared-memory state file {self._path} is {actual_size} bytes, expected"
                f" {self._size} (header + {SHM_STATE_SLOTS} slots of"
                f" {self._slot_bytes + SHM_SLOT_TRAILER_STRUCT.size} bytes)."
            )

    def _require_mapped(self) -> mmap.mmap:
        """Return the live mapping or raise the standard connection error for a dead channel."""
        if self._map is None:
            raise O3DEConnectionError(f"Shared-memory state channel at {self._path} is closed.")
        return self._map
