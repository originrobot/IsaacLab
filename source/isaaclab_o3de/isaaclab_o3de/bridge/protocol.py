# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Binary wire protocol v0 shared between Isaac Lab and the O3DE bridge.

This module is the single source of truth for the Python side of the protocol. The C++ counterpart
``Protocol.h`` in ``Gems/IsaacLabBridge`` must mirror these layouts exactly: any change has to be
applied to both ends in sync and must keep the C++ ``static_assert`` size checks passing.

All scalars are little-endian. A scene-state frame is a 32-byte header followed by one 36-byte
record per object. Control messages are single newline-terminated JSON lines.

C++ mirror contract for the ``Protocol.h`` author:

- ``object_id`` is a **signed** ``int32_t`` (format ``<i``), not ``uint32_t``. Negative ids are
  valid and must survive the round trip unchanged.
- The header field ``reserved`` (u16, offset 0x06) exists for future expansion. The sender must
  write zero; the receiver must ignore it and must not reject a frame over its contents.
- The header field ``publish_time_ms`` (u32, offset 0x1C; the ``pad`` word before protocol 2) is the
  low 32 bits of the publisher's wall clock, in milliseconds since the Unix epoch, taken when the
  frame was assembled. Both ends run on one machine (the state channel is shared memory), so the
  receiver measures publish-to-apply latency as ``(now_ms - publish_time_ms) mod 2**32``. Zero
  means "not stamped"; receivers must not reject a frame over this field.
- Extension policy: repurposing reserved bits or growing/reordering any field — or changing the
  control vocabulary below — bumps ``PROTOCOL_VERSION`` and lands on both ends in the same change.
  There is no implicit cross-version compatibility — a receiver rejects any version it does not
  implement exactly, and the O3DE side refuses a mismatched ``handshake_request`` up front.
- Version history: 2 repurposed the header ``pad`` as ``publish_time_ms``; 3 keeps the frame layout
  of 2 and changes the control vocabulary (strict handshake with ``mapping_versions``, and
  ``load_scene`` carrying ``mapping_version`` and, for mapping version 2, mesh visuals).
- Naming: ``PROTOCOL_VERSION`` (this wire), ``mapping_version`` (the scene-mapping schema, see
  :mod:`isaaclab_o3de.scene_import.robot_mapping`) and the kit's ``manifest_version`` are
  independent counters; never shorten any of them to a bare "v2".
- Poses (``position``, ``quat_xyzw``) are f32 on the wire; the Python side stores f64 and truncates
  at encode time. ``sim_time`` stays f64. This asymmetry is intentional: f32 precision is enough for
  poses, while the time stamp drives interpolation and is not truncated.
- Terminology: the docs call this protocol generation "v0", but that is a codename for the current
  development iteration; the on-wire ``version`` field is the u16 constant ``PROTOCOL_VERSION = 3``.
  Do not conflate the generation name with the wire value.
- ``decode_control`` tolerates trailing whitespace (including extra newlines) after the JSON
  document, because ``json.loads`` ignores it. This leniency is deliberate — do not tighten it.

Control-channel vocabulary — the JSON half of the wire, for the same ``Protocol.h`` author:

- Framing: every control message is one compact JSON object on a single line, terminated by one
  ``\n`` byte. There is no length prefix and no binary framing on this channel.
- Order of play: the **Python side connects and speaks first** — it sends the ``handshake_request``
  and only then waits for the ``handshake_response``. The O3DE side listens, answers the
  handshake, and replies to requests.
- Message types and their fields (the ``"type"`` key is mandatory in every message, and **every
  field name is snake_case** — ``protocol_version``, never ``protocolVersion`` or any other
  camelCase spelling; the C++ side must read and write these names exactly):
  - ``handshake_request``: ``protocol_version``, ``client``, ``capabilities``, and
    ``mapping_version`` (the schema version of the mapping the client will load)
  - ``handshake_response``: ``protocol_version`` (the **server's** version, never an echo),
    ``server``, ``accepted``, ``mapping_versions`` (every mapping version the server can
    spawn), plus ``reason`` on rejection. The server rejects (``accepted: false``) a request
    whose ``protocol_version`` differs from its own or whose ``mapping_version`` it cannot
    spawn; the client additionally refuses a response without ``mapping_versions`` (a server
    older than protocol 3, which echoed any requested version) or without its mapping version.
    A mismatch therefore fails the connect, instead of every later frame being dropped.
  - ``heartbeat``: no further fields
  - ``shutdown``: no further fields
  - ``state_frame``: ``data_b64``, the base64 text of the binary state-frame blob
  - ``load_scene``: the fully pre-resolved scene table the O3DE side rebuilds the scene from —
    ``mapping_version`` (1: placeholder boxes as below; 2: ``mesh_assets`` plus per-object
    ``visuals`` in place of ``shape``/``size``/``color``/``position``, see
    :func:`~isaaclab_o3de.bridge.state_publisher.build_visual_payload`); ``scene_id``;
    ``objects``, one entry per state-driven entity with its final ``name`` (the canonical name),
    ``id``, ``kind`` (``"robot-link"`` or ``"dynamic"``), and the placeholder-box spawn
    parameters ``shape``/``size``/``color``; ``statics``, one entry per spawn-once object with
    ``name``/``shape``/``size``/``color``/``position``; and ``shm``, the shared-memory state
    channel layout (``path``, ``header_bytes``, ``slots``, ``slot_bytes``). The ids arrive
    pre-assigned in ascending canonical-name order, so the O3DE side performs **no** name
    sorting and no id assignment of its own — it consumes the ids exactly as given, and the
    same ids are the ones every state frame carries.
    :func:`isaaclab_o3de.bridge.state_publisher.build_load_scene_message` is the authoritative
    constructor of this payload.
- **The O3DE side must not echo ``heartbeat`` or ``state_frame`` messages.** The Python client
  does not drain its receive buffer in the steady state, so every echoed byte piles up in the
  kernel socket buffers until they fill, wedging the whole control channel. The Task 0.4 C++
  half and the Task 0.5 on-device smoke test both depend on this rule.
"""

from __future__ import annotations

import json
import struct
import time
from dataclasses import dataclass
from typing import Any

PROTOCOL_VERSION = 3
"""Wire protocol version carried in every state-frame header and in the handshake.

Version 2 repurposed the header's trailing ``pad`` word as ``publish_time_ms``. Version 3 keeps
that frame layout and changes the control vocabulary: the strict handshake with
``mapping_versions`` and the ``mapping_version``-tagged ``load_scene`` (mesh visuals)."""

STATE_FRAME_MAGIC = 0x53_34_33_42
"""State-frame magic value; its little-endian wire bytes read as ``b"B34S"``."""

FLAG_VISIBLE = 0x1
"""Bit in :attr:`ObjectState.flags` marking the object as visible."""

STATE_HEADER_STRUCT = struct.Struct("<I H H Q d I I")
"""Frozen state-frame header layout: magic, version, reserved, sequence, sim_time, object_count, publish_time_ms."""

PUBLISH_TIME_MASK = 0xFFFF_FFFF
"""``publish_time_ms`` carries the low 32 bits of the wall-clock milliseconds (wraps every ~49.7 days)."""


def wall_clock_ms() -> int:
    """Return the low 32 bits of the current Unix-epoch wall clock, in milliseconds.

    This is the value :class:`SceneStateFrame` carries as ``publish_time_ms``. Zero is reserved for
    "not stamped", so the rare instant whose low 32 bits are zero is reported as 1 ms.
    """
    return (time.time_ns() // 1_000_000) & PUBLISH_TIME_MASK or 1


OBJECT_RECORD_STRUCT = struct.Struct("<i 3f 4f I")
"""Frozen per-object record layout: object_id, position, quat_xyzw, flags."""


class ProtocolError(RuntimeError):
    """Raised when a received blob violates the bridge protocol v0 wire format."""


@dataclass(frozen=True)
class ObjectState:
    """Transform and visibility state of a single simulated object."""

    object_id: int
    """Unique object identifier shared with the O3DE side; a signed 32-bit integer on the wire."""

    position: tuple[float, float, float]
    """Object position in world space, in meters."""

    quat_xyzw: tuple[float, float, float, float]
    """Object orientation as a quaternion in ``(x, y, z, w)`` order."""

    flags: int = 0
    """Bitfield of per-object flags, e.g. :data:`FLAG_VISIBLE`."""


@dataclass(frozen=True)
class SceneStateFrame:
    """One scene-state snapshot: a 32-byte header plus one record per object."""

    sequence: int
    """Monotonic frame sequence number."""

    sim_time: float
    """Simulation time stamp of the snapshot, in seconds."""

    objects: tuple[ObjectState, ...]
    """Per-object states encoded after the header. Constructors may pass any iterable; it is
    coerced to a tuple so frames built from lists compare equal to decoded frames."""

    publish_time_ms: int = 0
    """Low 32 bits of the publisher's Unix-epoch wall clock [ms] when the frame was assembled
    (see :func:`wall_clock_ms`); 0 means not stamped."""

    def __post_init__(self) -> None:
        """Coerce ``objects`` to a tuple, in place, despite the frozen dataclass."""
        object.__setattr__(self, "objects", tuple(self.objects))

    def encode(self) -> bytes:
        """Pack the header and one record per object into a wire blob.

        Returns:
            The encoded frame: a 32-byte header followed by ``len(objects)`` 36-byte records.
        """
        header = STATE_HEADER_STRUCT.pack(
            STATE_FRAME_MAGIC,
            PROTOCOL_VERSION,
            0,
            self.sequence,
            self.sim_time,
            len(self.objects),
            self.publish_time_ms & PUBLISH_TIME_MASK,
        )
        records = b"".join(
            OBJECT_RECORD_STRUCT.pack(state.object_id, *state.position, *state.quat_xyzw, state.flags)
            for state in self.objects
        )
        return header + records

    @classmethod
    def decode(cls, blob: bytes) -> SceneStateFrame:
        """Unpack a wire blob back into a frame, validating the header and the payload length.

        Args:
            blob: The encoded frame, as produced by :meth:`encode`.

        Returns:
            The decoded frame.

        Raises:
            ProtocolError: If the blob is shorter than the header, the magic or the protocol version
                do not match, or the payload length does not match the header's object count.
        """
        if len(blob) < STATE_HEADER_STRUCT.size:
            raise ProtocolError(
                f"State frame is truncated: expected at least {STATE_HEADER_STRUCT.size} bytes, got {len(blob)}."
            )
        magic, version, _reserved, sequence, sim_time, object_count, publish_time_ms = STATE_HEADER_STRUCT.unpack_from(
            blob
        )
        if magic != STATE_FRAME_MAGIC:
            raise ProtocolError(
                f"Invalid state-frame magic: 0x{magic:08X} (expected 0x{STATE_FRAME_MAGIC:08X}"
                f" ({STATE_FRAME_MAGIC.to_bytes(4, 'little')!r}))."
            )
        if version != PROTOCOL_VERSION:
            raise ProtocolError(f"Unsupported protocol version: {version} (expected {PROTOCOL_VERSION}).")
        expected_size = STATE_HEADER_STRUCT.size + object_count * OBJECT_RECORD_STRUCT.size
        if len(blob) != expected_size:
            raise ProtocolError(
                f"State-frame length mismatch: expected {expected_size} bytes for {object_count} object(s),"
                f" got {len(blob)}."
            )
        objects = []
        offset = STATE_HEADER_STRUCT.size
        for _ in range(object_count):
            object_id, px, py, pz, qx, qy, qz, qw, flags = OBJECT_RECORD_STRUCT.unpack_from(blob, offset)
            objects.append(
                ObjectState(object_id=object_id, position=(px, py, pz), quat_xyzw=(qx, qy, qz, qw), flags=flags)
            )
            offset += OBJECT_RECORD_STRUCT.size
        return cls(sequence=sequence, sim_time=sim_time, objects=tuple(objects), publish_time_ms=publish_time_ms)


def encode_control(message: dict[str, Any]) -> bytes:
    """Serialize a control message as one newline-terminated JSON line.

    Args:
        message: The control message payload.

    Returns:
        The UTF-8 encoded JSON document, terminated by a single newline.

    Raises:
        ValueError: If the message contains a value with no RFC 8259 JSON representation, such as
            NaN or Infinity floats. Failing fast on the sender side beats shipping a line that the
            C++ JSON parser is entitled to reject wholesale.
    """
    return (json.dumps(message, allow_nan=False) + "\n").encode("utf-8")


def decode_control(data: bytes) -> dict[str, Any]:
    """Deserialize one newline-terminated JSON control message.

    Args:
        data: The received wire bytes of a single control message.

    Returns:
        The decoded control message.

    Raises:
        ProtocolError: If the payload is not valid UTF-8, lacks the newline terminator, is not valid
            JSON, or is not a JSON object.
    """
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ProtocolError(f"Control message is not valid UTF-8: {error}.") from error
    if not text.endswith("\n"):
        raise ProtocolError("Control message is missing its newline terminator.")
    try:
        message = json.loads(text)
    except json.JSONDecodeError as error:
        raise ProtocolError(f"Control message is not valid JSON: {error}.") from error
    if not isinstance(message, dict):
        raise ProtocolError("Control message must be a JSON object.")
    return message
