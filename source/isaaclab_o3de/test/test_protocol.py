# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless unit tests for the O3DE bridge binary protocol."""

import struct

import pytest
from isaaclab_o3de.bridge import protocol

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_state_header_layout_is_frozen():
    assert protocol.STATE_HEADER_STRUCT.size == 32
    assert protocol.OBJECT_RECORD_STRUCT.size == 36


def test_encode_decode_roundtrip():
    frame = protocol.SceneStateFrame(
        sequence=120,
        sim_time=2.4,
        objects=[protocol.ObjectState(object_id=101, position=(0.2, 0.1, 0.5), quat_xyzw=(0.0, 0.0, 0.0, 1.0))],
    )
    blob = frame.encode()
    decoded = protocol.SceneStateFrame.decode(blob)
    assert decoded.sequence == 120
    assert decoded.sim_time == pytest.approx(2.4)
    assert decoded.objects[0].object_id == 101
    assert decoded.objects[0].quat_xyzw == (0.0, 0.0, 0.0, 1.0)


def test_decode_rejects_wrong_magic():
    blob = bytearray(protocol.SceneStateFrame(sequence=1, sim_time=0.0, objects=[]).encode())
    blob[0:4] = b"XXXX"
    with pytest.raises(protocol.ProtocolError):
        protocol.SceneStateFrame.decode(bytes(blob))


def test_decode_rejects_wrong_version():
    frame = protocol.SceneStateFrame(sequence=1, sim_time=0.0, objects=[])
    blob = bytearray(frame.encode())
    blob[4:6] = struct.pack("<H", protocol.PROTOCOL_VERSION + 1)
    with pytest.raises(protocol.ProtocolError):
        protocol.SceneStateFrame.decode(bytes(blob))


def test_control_message_roundtrip():
    msg = protocol.encode_control({"type": "handshake_request", "protocol_version": 1})
    assert protocol.decode_control(msg)["type"] == "handshake_request"


def test_state_frame_wire_format_is_frozen():
    """Freeze the exact wire bytes of one representative frame as a reference vector for Protocol.h.

    The frame exercises a negative object id, a non-trivial quaternion, and a flags bit, so a
    layout mistake (e.g. an unsigned id or a wxyz quat order) cannot pass by accident. The literal
    is 68 bytes: a 32-byte header (``<I H H Q d I I``) plus one 36-byte record (``<i 3f 4f I``),
    annotated field by field so the C++ mirror implementation can copy it as a test vector.
    """
    frame = protocol.SceneStateFrame(
        sequence=0x0102_0304_0506_0708,
        sim_time=1.5,
        objects=[
            protocol.ObjectState(object_id=-7, position=(1.0, -2.0, 3.0), quat_xyzw=(0.0, 0.5, 0.0, 0.5), flags=0x1)
        ],
    )
    blob = frame.encode()
    # fmt: off
    assert blob == (
        # -- state-frame header: 32 bytes, struct "<I H H Q d I I" --
        b"B34S"                              # 0x00  magic        u32 le  = 0x53343342 -> 42 33 34 53
        b"\x03\x00"                          # 0x04  version      u16 le  = 3          -> 03 00
        b"\x00\x00"                          # 0x06  reserved     u16 le  = 0 (write zero, ignore on read)
        b"\x08\x07\x06\x05\x04\x03\x02\x01"  # 0x08  sequence     u64 le  = 0x0102030405060708
        b"\x00\x00\x00\x00\x00\x00\xf8\x3f"  # 0x10  sim_time     f64 le  = 1.5        -> 00 00 00 00 00 00 F8 3F
        b"\x01\x00\x00\x00"                  # 0x18  object_count u32 le  = 1          -> 01 00 00 00
        b"\x00\x00\x00\x00"                  # 0x1C  publish_time u32 le  = 0 (not stamped)
        # -- object record: 36 bytes, struct "<i 3f 4f I" --
        b"\xf9\xff\xff\xff"                  # 0x20  object_id    i32 le  = -7 (signed!) -> F9 FF FF FF
        b"\x00\x00\x80\x3f"                  # 0x24  position.x   f32 le  = 1.0        -> 00 00 80 3F
        b"\x00\x00\x00\xc0"                  # 0x28  position.y   f32 le  = -2.0       -> 00 00 00 C0
        b"\x00\x00\x40\x40"                  # 0x2C  position.z   f32 le  = 3.0        -> 00 00 40 40
        b"\x00\x00\x00\x00"                  # 0x30  quat.x       f32 le  = 0.0        -> 00 00 00 00
        b"\x00\x00\x00\x3f"                  # 0x34  quat.y       f32 le  = 0.5        -> 00 00 00 3F
        b"\x00\x00\x00\x00"                  # 0x38  quat.z       f32 le  = 0.0        -> 00 00 00 00
        b"\x00\x00\x00\x3f"                  # 0x3C  quat.w       f32 le  = 0.5        -> 00 00 00 3F
        b"\x01\x00\x00\x00"                  # 0x40  flags        u32 le  = 0x1 (FLAG_VISIBLE) -> 01 00 00 00
    )
    # fmt: on
    # The magic must stay pinned in both representations: as the wire prefix and as the packed constant.
    assert blob[:4] == b"B34S"
    assert struct.pack("<I", protocol.STATE_FRAME_MAGIC) == b"B34S"


def test_publish_time_ms_rides_in_the_header_tail_and_roundtrips():
    # Protocol 2 carries the publisher's wall-clock stamp in the header's last u32 (offset 0x1C,
    # the pad word of protocol 1); the O3DE side reads it there to measure end-to-end latency.
    frame = protocol.SceneStateFrame(sequence=3, sim_time=0.25, objects=[], publish_time_ms=0xDEAD_BEEF)
    blob = frame.encode()
    assert blob[0x1C:0x20] == struct.pack("<I", 0xDEAD_BEEF)
    assert protocol.SceneStateFrame.decode(blob) == frame
    # Only the low 32 bits travel: a full epoch-millisecond value is truncated on encode.
    wide = protocol.SceneStateFrame(sequence=3, sim_time=0.25, objects=[], publish_time_ms=(5 << 32) | 42)
    assert protocol.SceneStateFrame.decode(wide.encode()).publish_time_ms == 42


def test_wall_clock_ms_is_low_32_bits_of_epoch_milliseconds(monkeypatch):
    monkeypatch.setattr(protocol.time, "time_ns", lambda: ((7 << 32) + 1234) * 1_000_000 + 999_999)
    assert protocol.wall_clock_ms() == 1234
    # Zero is the "not stamped" sentinel, so an instant whose low bits are zero reports 1 ms.
    monkeypatch.setattr(protocol.time, "time_ns", lambda: (7 << 32) * 1_000_000)
    assert protocol.wall_clock_ms() == 1


def test_decode_rejects_truncated_header():
    # A torn shared-memory read can hand over a partial frame; the first 10 bytes of a real frame
    # must be rejected before any field is trusted.
    partial = protocol.SceneStateFrame(sequence=1, sim_time=0.0, objects=[]).encode()[:10]
    with pytest.raises(protocol.ProtocolError, match="truncated"):
        protocol.SceneStateFrame.decode(partial)


def test_decode_rejects_object_count_overstating_payload():
    frame = protocol.SceneStateFrame(
        sequence=1,
        sim_time=0.0,
        objects=[protocol.ObjectState(object_id=1, position=(0.0, 0.0, 0.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0))],
    )
    blob = bytearray(frame.encode())
    blob[24:28] = struct.pack("<I", 2)  # header claims two objects, but only one record follows
    with pytest.raises(protocol.ProtocolError, match=r"length mismatch: expected 104 bytes for 2 object\(s\), got 68"):
        protocol.SceneStateFrame.decode(bytes(blob))


def test_decode_rejects_object_count_understating_payload():
    frame = protocol.SceneStateFrame(
        sequence=1,
        sim_time=0.0,
        objects=[protocol.ObjectState(object_id=1, position=(0.0, 0.0, 0.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0))],
    )
    blob = bytearray(frame.encode())
    blob[24:28] = struct.pack("<I", 0)  # header claims zero objects, but a full record follows
    with pytest.raises(protocol.ProtocolError, match=r"length mismatch: expected 32 bytes for 0 object\(s\), got 68"):
        protocol.SceneStateFrame.decode(bytes(blob))


def test_decode_control_rejects_invalid_json():
    with pytest.raises(protocol.ProtocolError, match="not valid JSON"):
        protocol.decode_control(b'{"type": "handshake"\n')


def test_decode_control_rejects_missing_newline():
    with pytest.raises(protocol.ProtocolError, match="newline"):
        protocol.decode_control(b'{"type": "handshake"}')


def test_decode_control_rejects_non_object_json():
    with pytest.raises(protocol.ProtocolError, match="JSON object"):
        protocol.decode_control(b"[1, 2]\n")


def test_decode_control_rejects_non_utf8():
    with pytest.raises(protocol.ProtocolError, match="UTF-8"):
        protocol.decode_control(b"\xff\xfe{}\n")


def test_encode_control_rejects_nan_and_infinity():
    # RFC 8259 has no NaN/Infinity; a line carrying them would be dropped wholesale by the C++ side.
    with pytest.raises(ValueError, match="not JSON compliant"):
        protocol.encode_control({"eye": [float("nan"), 0.0]})
    with pytest.raises(ValueError, match="not JSON compliant"):
        protocol.encode_control({"eye": [float("inf"), 0.0]})
