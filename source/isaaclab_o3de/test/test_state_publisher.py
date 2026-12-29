# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless unit tests for the O3DE bridge state publisher and shared-memory state channel.

The publisher is exercised against :class:`FakeProvider`, a duck-typed stand-in for
:class:`isaaclab.scene_data.scene_data_provider.SceneDataProvider` that implements the *real*
``create_mapping``/``get_transforms`` semantics (source-indexed scatter mapping, ``None`` for an
identical layout, ``False`` before publication) with genuine warp arrays — no Isaac Sim/Kit
required. The shared-memory channel tests pin the file layout (32-byte header, 16-byte slot
trailer, two slots) byte for byte, because the O3DE C++ mirror in ``Gems/IsaacLabBridge`` must
reproduce it exactly.

The control-channel backlog tests use :class:`_OneShotListener`, a minimal one-connection
listener, rather than ``test_transport.StubO3DEServer`` — the ``isaaclab_o3de.test`` package is
not importable from a test module, and each case needs only one hardcoded behavior anyway.
"""

from __future__ import annotations

import contextlib
import socket
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import warp as wp
from isaaclab_o3de.bridge import protocol, state_publisher, transport
from isaaclab_o3de.scene_import import robot_mapping

from isaaclab.scene_data import SceneDataFormat

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

EXAMPLE_MAPPING_PATH = Path(robot_mapping.__file__).parent / "mappings" / "franka_table.json"
"""The shipped Franka example scene, the same file ``test_robot_mapping`` pins the id table against."""

SHM_HEADER_BYTES = 32
"""Pinned header size — the C++ mirror's ``static_assert`` must agree with this number."""

SHM_SLOT_TRAILER_BYTES = 16
"""Pinned slot-trailer size — the C++ mirror's ``static_assert`` must agree with this number."""

STATE_SLOT_COUNT = 2
"""Double-buffered slots: the writer alternates while the reader follows ``active_slot``."""


def _example_mapping() -> robot_mapping.RobotMapping:
    """Load the shipped example mapping (13 state objects, 1 static object)."""
    return robot_mapping.load(EXAMPLE_MAPPING_PATH)


def _binding_table() -> list[tuple[robot_mapping.LinkSpec | robot_mapping.ObjectSpec, str, int]]:
    """The example mapping's ``(spec, canonical_name, object_id)`` triples, in ascending id order."""
    return list(_example_mapping().iter_state_objects())


def _prim_path(canonical_name: str) -> str:
    """Build a unique, plausible prim path for a canonical object name."""
    return "/World/bridge/" + canonical_name.replace(":", "/")


def _pose_for(object_id: int) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Return a distinguishable, float32-exact pose for an object id.

    Every component is a dyadic rational (a multiple of a power of two), so the values survive
    the warp float32 round trip and the wire encode/decode exactly and assert with ``==``.
    """
    position = (float(object_id), object_id * 0.5, -object_id * 0.25)
    quat_xyzw = (object_id * 0.125, 0.25, 0.0, 1.0)
    return position, quat_xyzw


def _expected_objects() -> tuple[protocol.ObjectState, ...]:
    """The exact per-object records ``step`` must produce for the example mapping, in id order."""
    return tuple(
        protocol.ObjectState(
            object_id=object_id,
            position=_pose_for(object_id)[0],
            quat_xyzw=_pose_for(object_id)[1],
            flags=protocol.FLAG_VISIBLE,
        )
        for _spec, _canonical, object_id in _binding_table()
    )


class FakeBackend:
    """Duck-typed stand-in for :class:`isaaclab.scene_data.scene_data_backend.SceneDataBackend`."""

    def __init__(self, transform_paths: tuple[str, ...]) -> None:
        self.transform_paths = transform_paths
        """Unique native body paths in publication order, fixed for the layout's lifetime."""


class FakeProvider:
    """Duck-typed stand-in for the real scene-data provider, mirroring its mapping semantics.

    Implements exactly the three members the publisher consumes:

    - ``backend.transform_paths``: the native publication order;
    - ``create_mapping(paths)``: the *real* semantics from ``scene_data_provider.py`` — a
      source-indexed int32 warp array whose entry ``i`` gives the destination index of native
      transform ``i`` (``-1`` skips it), or ``None`` when the desired order is exactly the
      native order;
    - ``get_transforms(output, mapping=None)``: fills ``output`` with real warp arrays following
      the mapping, and returns ``False`` while ``published`` is off (the pre-publication state).

    Args:
        transform_paths: The native publication order.
        poses: Prim path to ``(position, quat_xyzw)`` — the pose of the object each path drives.
    """

    def __init__(self, transform_paths: tuple[str, ...], poses: dict[str, tuple[tuple, tuple]]) -> None:
        self.backend = FakeBackend(transform_paths)
        self.published = True
        self._poses = dict(poses)

    def create_mapping(self, paths: list[str | None]) -> wp.array | None:
        """Mirror ``SceneDataProvider.create_mapping``: source-indexed scatter, ``None`` if identical."""
        input_paths, paths = tuple(self.backend.transform_paths), tuple(paths)
        sources = {path: index for index, path in enumerate(input_paths)}
        destinations = {path: index for index, path in enumerate(paths) if path is not None}
        if len(sources) != len(input_paths) or len(destinations) != len(paths) - paths.count(None):
            raise ValueError("Transform paths must be unique; only destination None slots may repeat.")
        if input_paths == paths:
            return None
        mapping = np.full(len(input_paths), -1, dtype=np.int32)
        for destination, path in enumerate(paths):
            mapping[sources[path]] = destination  # KeyError: a destination with no native publication
        return wp.array(mapping, dtype=wp.int32)

    def get_transforms(self, output: object, mapping: wp.array | None = None) -> bool:
        """Fill ``output`` with real warp arrays in the requested order, like the provider does."""
        if not self.published or not self.backend.transform_paths:
            return False
        native_pos = np.stack([self._poses[path][0] for path in self.backend.transform_paths]).astype(np.float32)
        native_quat = np.stack([self._poses[path][1] for path in self.backend.transform_paths]).astype(np.float32)
        if mapping is None:
            # Passthrough binding: the native order is already the requested order.
            output.positions = wp.array(native_pos, dtype=wp.vec3f)  # type: ignore[attr-defined]
            output.orientations = wp.array(native_quat, dtype=wp.quatf)  # type: ignore[attr-defined]
            return True
        # Remapped binding: entry i of the mapping says where native transform i lands (-1 drops it).
        count = len(self.backend.transform_paths)
        positions = np.zeros((count, 3), dtype=np.float32)
        orientations = np.zeros((count, 4), dtype=np.float32)
        for source, destination in enumerate(mapping.numpy()):
            if destination >= 0:
                positions[destination] = native_pos[source]
                orientations[destination] = native_quat[source]
        output.positions = wp.array(positions, dtype=wp.vec3f)  # type: ignore[attr-defined]
        output.orientations = wp.array(orientations, dtype=wp.quatf)  # type: ignore[attr-defined]
        return True


class RecordingChannel(transport.StateChannel):
    """StateChannel that records written frames instead of shipping them."""

    def __init__(self) -> None:
        self.frames: list[protocol.SceneStateFrame] = []

    def write(self, frame: protocol.SceneStateFrame) -> None:
        self.frames.append(frame)


class _OneShotListener:
    """Threaded minimal stand-in for the O3DE listener: accept one connection, run one handler.

    The full-protocol stand-in lives in ``test_transport.StubO3DEServer``; the backlog tests
    here each need a single hardcoded peer behavior, so they take this minimal one instead.

    Args:
        handle: Runs inside the accepted ``with conn`` block; returning closes the connection.
    """

    def __init__(self, handle: Callable[[socket.socket], None]) -> None:
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(1)
        self.port = self._listener.getsockname()[1]
        self._thread = threading.Thread(target=self._serve, args=(handle,), daemon=True, name=f"oneshot-{self.port}")
        self._thread.start()

    def _serve(self, handle: Callable[[socket.socket], None]) -> None:
        try:
            conn, _address = self._listener.accept()
        except OSError:
            return  # the listener was closed before anyone connected
        with conn:
            with contextlib.suppress(OSError):
                handle(conn)  # returning closes the connection: the peer sees EOF

    def close(self) -> None:
        """Stop the listener and join the serve thread. Idempotent, and never raises."""
        with contextlib.suppress(OSError):
            self._listener.close()
        self._thread.join(timeout=2.0)


def _bound_publisher(backend_paths: tuple[str, ...]) -> tuple[state_publisher.StatePublisher, FakeProvider]:
    """Build a publisher over the example mapping, bound to a fake provider over ``backend_paths``.

    The provider's pose table is keyed by the object each path drives, so a frame produced under
    a backend order different from the binding order proves the mapping scatter is correct.
    """
    table = _binding_table()
    prim_paths = {canonical: _prim_path(canonical) for _spec, canonical, _object_id in table}
    poses = {prim_paths[canonical]: _pose_for(object_id) for _spec, canonical, object_id in table}
    provider = FakeProvider(backend_paths, poses)
    publisher = state_publisher.StatePublisher(_example_mapping())
    publisher.bind(provider, prim_paths)
    return publisher, provider


def _id_ordered_paths() -> tuple[str, ...]:
    """The example's prim paths in ascending id order — the binding's desired output order."""
    return tuple(_prim_path(canonical) for _spec, canonical, _object_id in _binding_table())


def test_step_publishes_id_ordered_frame_with_monotonic_sequence():
    # The backend publishes in reverse id order, so the provider's mapping must scatter every
    # native transform into its bound slot; the poses prove the scatter landed correctly.
    publisher, _provider = _bound_publisher(tuple(reversed(_id_ordered_paths())))
    frame = publisher.step(sim_time=1.5)
    assert frame is not None
    expected = _expected_objects()
    assert frame.objects == expected
    assert [state.object_id for state in frame.objects] == list(range(1, len(expected) + 1))
    assert frame.sim_time == 1.5
    assert frame.sequence == 1
    # The sequence is internal and monotonic across steps.
    second = publisher.step(sim_time=1.6)
    assert second is not None
    assert second.sequence == 2
    # A caller-supplied output (the real Vec3_Quat) works identically; the lazy import stays cold.
    output = SceneDataFormat.Vec3_Quat()
    third = publisher.step(sim_time=1.7, output=output)
    assert third is not None
    assert third.sequence == 3
    assert third.objects == expected
    # A backend whose order equals the binding order yields a None mapping (same-order
    # passthrough) and the identical frame contents.
    passthrough_publisher, _provider = _bound_publisher(_id_ordered_paths())
    passthrough = passthrough_publisher.step(sim_time=2.0)
    assert passthrough is not None
    assert passthrough.objects == expected


def test_step_stamps_each_frame_with_the_wall_clock(monkeypatch):
    # Every frame carries the publish wall-clock stamp so O3DE can report publish-to-apply latency.
    stamps = iter([1_000, 1_016])
    monkeypatch.setattr(protocol, "wall_clock_ms", lambda: next(stamps))
    publisher, _provider = _bound_publisher(_id_ordered_paths())
    first = publisher.step(sim_time=0.1)
    second = publisher.step(sim_time=0.2)
    assert first is not None and second is not None
    assert (first.publish_time_ms, second.publish_time_ms) == (1_000, 1_016)
    assert protocol.SceneStateFrame.decode(second.encode()).publish_time_ms == 1_016


def test_step_marks_every_published_record_visible():
    # Visibility rides in bit 0 of every record's flags. The provider has no per-body
    # visibility, and the publisher ships only shown objects, so every record must carry
    # FLAG_VISIBLE - a zero flags word tells the O3DE side to hide the entity.
    publisher, _provider = _bound_publisher(_id_ordered_paths())
    frame = publisher.step(sim_time=0.5)
    assert frame is not None
    assert frame.objects
    assert all(state.flags & protocol.FLAG_VISIBLE for state in frame.objects)
    decoded = protocol.SceneStateFrame.decode(frame.encode())
    assert {state.flags for state in decoded.objects} == {protocol.FLAG_VISIBLE}


def test_bind_rejects_incomplete_coverage_extra_paths_and_unknown_prim_paths():
    publisher, provider = _bound_publisher(_id_ordered_paths())
    complete = {canonical: _prim_path(canonical) for _spec, canonical, _object_id in _binding_table()}

    # Missing keys: the error lists every canonical name without a prim path.
    with pytest.raises(ValueError, match="missing") as excinfo:
        publisher.bind(provider, {name: path for name, path in complete.items() if "panda_link0" not in name})
    assert "robot:franka:panda_link0" in str(excinfo.value)

    # Extra keys: the error lists every prim path no binding consumes.
    with pytest.raises(ValueError, match="unexpected") as excinfo:
        publisher.bind(provider, {**complete, "robot:franka:ghost": "/World/bridge/robot/franka/ghost"})
    assert "robot:franka:ghost" in str(excinfo.value)

    # A path with no native publication: the error names the canonical name and the path, and
    # carries the backend's available transform paths so the mismatch is diagnosable in place.
    with pytest.raises(ValueError, match="no native publication") as excinfo:
        publisher.bind(provider, {**complete, "robot:franka:panda_link0": "/World/no_such_prim"})
    assert "robot:franka:panda_link0" in str(excinfo.value)
    assert "/World/no_such_prim" in str(excinfo.value)
    assert "13 transform path(s)" in str(excinfo.value)
    assert "/World/bridge/dynamic/cube_a" in str(excinfo.value)


def test_bind_rejects_two_objects_bound_to_the_same_prim_path():
    # Two canonical names must not map to one prim path: a native transform cannot feed two
    # output slots. bind()'s own pre-check reports both conflicting names and the shared path,
    # instead of deferring to the provider's terser mapping-creation failure.
    publisher, provider = _bound_publisher(_id_ordered_paths())
    complete = {canonical: _prim_path(canonical) for _spec, canonical, _object_id in _binding_table()}
    first, second, *_rest = sorted(complete)
    duplicated = {**complete, second: complete[first]}
    with pytest.raises(ValueError, match="same prim path") as excinfo:
        publisher.bind(provider, duplicated)
    # Both sides of the conflict are named, plus the path they fight over.
    assert first in str(excinfo.value)
    assert second in str(excinfo.value)
    assert complete[first] in str(excinfo.value)


def test_bind_absent_path_error_truncates_the_backend_transform_path_listing():
    # With more backend paths than the error lists, it must truncate instead of dumping them
    # all: 13 bound paths plus 10 spare publications is 23 available, of which only the first
    # 20 are listed and the rest are summed up.
    table = _binding_table()
    complete = {canonical: _prim_path(canonical) for _spec, canonical, _object_id in table}
    bound_paths = tuple(_id_ordered_paths())
    spare_paths = tuple(f"/World/spare/publication_{index}" for index in range(10))
    provider = FakeProvider((*bound_paths, *spare_paths), poses={})
    publisher = state_publisher.StatePublisher(_example_mapping())
    assert len(bound_paths) + len(spare_paths) > state_publisher.MAX_AVAILABLE_PATHS_IN_BIND_ERROR
    with pytest.raises(ValueError, match="no native publication") as excinfo:
        publisher.bind(provider, {**complete, "robot:franka:panda_link0": "/World/no_such_prim"})
    text = str(excinfo.value)
    assert f"{len(bound_paths) + len(spare_paths)} transform path(s)" in text
    assert bound_paths[0] in text  # the listing starts at the backend's own order
    assert spare_paths[6] in text  # ... and covers the first 20 entries ...
    assert spare_paths[7] not in text  # ... truncating everything past that
    assert "(+3 more)" in text


def test_step_returns_none_and_publishes_nothing_before_publication():
    publisher, provider = _bound_publisher(tuple(reversed(_id_ordered_paths())))
    provider.published = False  # the backend has not published transforms yet
    assert publisher.step(sim_time=1.0) is None
    channel = RecordingChannel()
    assert publisher.publish(channel, sim_time=1.0) is False
    assert channel.frames == []
    # A skipped step must not consume a sequence number: the first successful publish is 1.
    provider.published = True
    assert publisher.publish(channel, sim_time=1.0) is True
    assert [written.sequence for written in channel.frames] == [1]
    # The skipped steps consumed nothing either: the next step continues at 2.
    frame = publisher.step(sim_time=1.2)
    assert frame is not None
    assert frame.sequence == 2


def test_reset_restarts_the_sequence_at_one():
    publisher, _provider = _bound_publisher(_id_ordered_paths())
    for expected_sequence in (1, 2, 3):
        frame = publisher.step(sim_time=float(expected_sequence))
        assert frame is not None
        assert frame.sequence == expected_sequence
    publisher.reset()
    frame = publisher.step(sim_time=4.0)
    assert frame is not None
    assert frame.sequence == 1


def test_build_load_scene_message_carries_the_full_pre_resolved_object_table(tmp_path):
    mapping = _example_mapping()
    channel = transport.SharedMemoryStateChannel(tmp_path / "state.bin", frame_bytes=512)
    try:
        shm = channel.describe()
        assert Path(shm["path"]).is_absolute()
        message = state_publisher.build_load_scene_message(mapping, shm)
    finally:
        channel.close()
        channel.unlink()
    assert message["type"] == "load_scene"
    assert message["scene_id"] == "franka_table"
    # Every state-driven object arrives pre-resolved, in ascending id order — the O3DE side
    # applies no name sorting and no id assignment of its own.
    objects = message["objects"]
    assert len(objects) == 13
    assert [entry["id"] for entry in objects] == list(range(1, 14))
    for entry, (_spec, canonical, object_id) in zip(objects, mapping.iter_state_objects(), strict=True):
        assert entry["name"] == canonical
        assert entry["id"] == object_id
        expected_kind = "robot-link" if canonical.startswith("robot:") else "dynamic"
        assert entry["kind"] == expected_kind
    assert sum(entry["kind"] == "robot-link" for entry in objects) == 11
    assert sum(entry["kind"] == "dynamic" for entry in objects) == 2
    assert objects[0] == {
        "name": "dynamic:cube_a",
        "id": 1,
        "kind": "dynamic",
        "shape": "box",
        "size": [0.08, 0.08, 0.08],
        "color": [0.9, 0.3, 0.2],
    }
    assert objects[4] == {
        "name": "robot:franka:panda_link0",
        "id": 5,
        "kind": "robot-link",
        "shape": "box",
        "size": [0.12, 0.12, 0.14],
        "color": [0.3, 0.3, 0.35],
    }
    # Statics spawn once and never enter the state stream. The shipped example carries one
    # (the table); the multi-static case is pinned on a synthetic mapping below.
    assert message["statics"] == [
        {
            "name": "table",
            "shape": "box",
            "size": [1.6, 0.9, 0.05],
            "color": [0.55, 0.4, 0.25],
            "position": [0.55, 0.0, 0.575],
        }
    ]
    # The shm block is the channel's own layout description, carried verbatim.
    assert message["shm"] == {
        "path": shm["path"],
        "header_bytes": SHM_HEADER_BYTES,
        "slots": STATE_SLOT_COUNT,
        "slot_bytes": 512,
    }

    two_statics = robot_mapping.RobotMapping(
        mapping_version=robot_mapping.MAPPING_VERSION,
        scene_id="two_statics",
        robots=(
            robot_mapping.RobotSpec(
                name="arm",
                links=(robot_mapping.LinkSpec(link="base", size=(0.1, 0.1, 0.1), color=(0.5, 0.5, 0.5)),),
            ),
        ),
        static_objects=(
            robot_mapping.ObjectSpec("floor", "box", (2.0, 2.0, 0.1), (0.5, 0.5, 0.5), (0.0, 0.0, 0.0)),
            robot_mapping.ObjectSpec("wall", "box", (2.0, 0.1, 1.0), (0.4, 0.4, 0.4), (0.0, 1.0, 0.0)),
        ),
        dynamic_objects=(),
        camera_mounts=(),
    )
    shm_block = {"path": "x", "header_bytes": SHM_HEADER_BYTES, "slots": STATE_SLOT_COUNT, "slot_bytes": 8}
    message = state_publisher.build_load_scene_message(two_statics, shm_block)
    assert [entry["name"] for entry in message["statics"]] == ["floor", "wall"]
    assert message["statics"][1]["position"] == [0.0, 1.0, 0.0]
    assert [entry["id"] for entry in message["objects"]] == [1]
    assert message["shm"]["path"] == "x"


def test_shm_header_and_trailer_layouts_are_pinned():
    # Byte-for-byte layout pins: the C++ mirror's struct must pack the identical fields in order.
    assert transport.SHM_HEADER_STRUCT.size == SHM_HEADER_BYTES
    assert transport.SHM_HEADER_STRUCT.pack(b"O3SB", 1, 2, 500, 0, 7, 1, 0) == (
        b"O3SB"
        + (1).to_bytes(2, "little")  # version
        + (2).to_bytes(2, "little")  # slots
        + (500).to_bytes(4, "little")  # slot_bytes
        + (0).to_bytes(4, "little")  # reserved
        + (7).to_bytes(8, "little")  # write_seq
        + (1).to_bytes(4, "little")  # active_slot
        + (0).to_bytes(4, "little")  # pad
    )
    assert transport.SHM_SLOT_TRAILER_STRUCT.size == SHM_SLOT_TRAILER_BYTES
    assert transport.SHM_SLOT_TRAILER_STRUCT.pack(b"O3SL", 7, 68) == (
        b"O3SL"
        + (7).to_bytes(8, "little")  # sequence
        + (68).to_bytes(4, "little")  # payload_bytes
    )


def test_shm_channel_creates_a_sized_file_and_describes_its_layout(tmp_path):
    frame_bytes = 500  # the 13-object example frame: 32 + 13 * 36 wire bytes
    path = tmp_path / "state.bin"
    channel = transport.SharedMemoryStateChannel(path, frame_bytes=frame_bytes)
    try:
        assert path.stat().st_size == SHM_HEADER_BYTES + STATE_SLOT_COUNT * (frame_bytes + SHM_SLOT_TRAILER_BYTES)
        assert channel.describe() == {
            "path": str(path),
            "header_bytes": SHM_HEADER_BYTES,
            "slots": STATE_SLOT_COUNT,
            "slot_bytes": frame_bytes,
        }
    finally:
        channel.close()
    # Reopening an existing file reuses it: nothing was written, so no frame is readable yet.
    reopened = transport.SharedMemoryStateChannel(path, frame_bytes=frame_bytes)
    try:
        assert reopened.read_latest() is None
    finally:
        reopened.close()
        reopened.unlink()
    assert not path.exists()
    # A file that is not a state channel (bad magic) must be rejected, not clobbered.
    junk = tmp_path / "junk.bin"
    junk.write_bytes(b"JUNK" * 64)
    with pytest.raises(transport.O3DEConnectionError, match="magic"):
        transport.SharedMemoryStateChannel(junk, frame_bytes=frame_bytes)
    # A header from another layout version is rejected the same way.
    other_version = tmp_path / "version.bin"
    other_version.write_bytes(transport.SHM_HEADER_STRUCT.pack(b"O3SB", 99, 2, frame_bytes, 0, 0, 0, 0))
    with pytest.raises(transport.O3DEConnectionError, match="version"):
        transport.SharedMemoryStateChannel(other_version, frame_bytes=frame_bytes)


def test_shm_channel_write_read_roundtrip_across_two_instances(tmp_path):
    frame = protocol.SceneStateFrame(sequence=9, sim_time=2.5, objects=_expected_objects())
    frame_bytes = len(frame.encode())
    writer = transport.SharedMemoryStateChannel(tmp_path / "state.bin", frame_bytes=frame_bytes)
    try:
        reader = transport.SharedMemoryStateChannel(tmp_path / "state.bin", frame_bytes=frame_bytes)
        try:
            assert reader.read_latest() is None  # nothing written yet
            writer.write(frame)
            read_back = reader.read_latest()
            assert read_back is not None
            assert read_back == frame
            assert read_back.encode() == frame.encode()  # byte-for-byte identical wire bytes
            # A newer frame replaces the previous one; the reader follows the header.
            newer = protocol.SceneStateFrame(sequence=10, sim_time=2.6, objects=frame.objects[:1])
            writer.write(newer)
            assert reader.read_latest() == newer
            # A frame larger than the slot capacity must be rejected, not written torn — and as
            # a ValueError, because a sizing bug must not masquerade as a dead bridge (Task
            # 1.4's step loop catches O3DEConnectionError as a disconnection).
            oversized = protocol.SceneStateFrame(sequence=11, sim_time=2.7, objects=(*frame.objects, frame.objects[0]))
            with pytest.raises(ValueError, match="exceeds"):
                writer.write(oversized)
        finally:
            reader.close()
    finally:
        writer.close()
        writer.unlink()
    assert not (tmp_path / "state.bin").exists()


def test_shm_channel_detects_a_torn_slot_trailer(tmp_path):
    frame = protocol.SceneStateFrame(
        sequence=4,
        sim_time=0.5,
        objects=(protocol.ObjectState(object_id=1, position=(1.0, 2.0, 3.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0)),),
    )
    frame_bytes = len(frame.encode())
    writer = transport.SharedMemoryStateChannel(tmp_path / "state.bin", frame_bytes=frame_bytes)
    reader = transport.SharedMemoryStateChannel(tmp_path / "state.bin", frame_bytes=frame_bytes)
    try:
        writer.write(frame)
        assert reader.read_latest() == frame
        # Locate the active slot's trailer exactly the way the reader protocol does.
        header = transport.SHM_HEADER_STRUCT.unpack_from(reader._map, 0)  # noqa: SLF001 - corruption injection
        active_slot, slot_bytes = header[6], header[3]
        trailer_offset = SHM_HEADER_BYTES + active_slot * (slot_bytes + SHM_SLOT_TRAILER_BYTES) + slot_bytes
        # Corrupt the trailer magic in place, as a crash between payload and trailer would leave it.
        reader._map[trailer_offset : trailer_offset + 4] = b"XXXX"  # noqa: SLF001 - corruption injection
        assert reader.read_latest() is None
        # Restore the magic but disagree with the header's write_seq: still torn, still None.
        transport.SHM_SLOT_TRAILER_STRUCT.pack_into(
            reader._map, trailer_offset, b"O3SL", frame.sequence + 1, frame_bytes
        )
        assert reader.read_latest() is None
        # A consistent trailer reads again.
        transport.SHM_SLOT_TRAILER_STRUCT.pack_into(reader._map, trailer_offset, b"O3SL", frame.sequence, frame_bytes)
        assert reader.read_latest() == frame
    finally:
        reader.close()
        writer.close()
        writer.unlink()


def test_shm_channel_operations_after_close_raise_connection_error(tmp_path):
    # Plan Task 1.2 Step 1: "publish() raises O3DEConnectionError after disconnection". A
    # closed state channel must fail every operation loudly — a silent drop would wedge the
    # caller's disconnect detection instead of driving it.
    publisher, _provider = _bound_publisher(_id_ordered_paths())
    channel = transport.SharedMemoryStateChannel(tmp_path / "state.bin", frame_bytes=512)
    channel.close()
    channel.close()  # idempotence: the second close stays a no-op
    frame = protocol.SceneStateFrame(sequence=1, sim_time=0.0, objects=())
    with pytest.raises(transport.O3DEConnectionError, match="is closed"):
        channel.write(frame)
    with pytest.raises(transport.O3DEConnectionError, match="is closed"):
        channel.read_latest()
    # publish() assembles the frame first, then the channel's write fails — the disconnect
    # surfaces through the StateChannel interface the visualizer will drive.
    with pytest.raises(transport.O3DEConnectionError, match="is closed"):
        publisher.publish(channel, sim_time=1.0)
    channel.unlink()


def test_shm_channel_crash_mid_write_leaves_the_previous_frame_readable(tmp_path):
    # Task 1.3's acceptance kills the Python writer mid-stream; this is the crash-safety claim
    # the class docstring makes, pinned: a writer that dies between the trailer publish and the
    # header publish (payload and trailer in the inactive slot, header untouched) leaves the
    # previous frame fully readable — never a half frame of the new one.
    frame_a = protocol.SceneStateFrame(
        sequence=8,
        sim_time=1.5,
        objects=(protocol.ObjectState(object_id=1, position=(1.0, 2.0, 3.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0)),),
    )
    frame_b = protocol.SceneStateFrame(
        sequence=9,
        sim_time=1.6,
        objects=(protocol.ObjectState(object_id=2, position=(4.0, 5.0, 6.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0)),),
    )
    path = tmp_path / "state.bin"
    frame_bytes = max(len(frame.encode()) for frame in (frame_a, frame_b))
    writer = transport.SharedMemoryStateChannel(path, frame_bytes=frame_bytes)
    reader = transport.SharedMemoryStateChannel(path, frame_bytes=frame_bytes)
    try:
        writer.write(frame_a)
        assert reader.read_latest() == frame_a
        # Simulate the crash: fill the slot the header does not point at — frame B's payload
        # and trailer — and never publish the header, exactly where a killed writer stops.
        header = transport.SHM_HEADER_STRUCT.unpack_from(reader._map, 0)  # noqa: SLF001 - crash simulation
        active_slot, slot_bytes = header[6], header[3]
        inactive_slot = (active_slot + 1) % STATE_SLOT_COUNT
        payload = frame_b.encode()
        slot_offset = SHM_HEADER_BYTES + inactive_slot * (slot_bytes + SHM_SLOT_TRAILER_BYTES)
        reader._map[slot_offset : slot_offset + len(payload)] = payload  # noqa: SLF001 - crash simulation
        transport.SHM_SLOT_TRAILER_STRUCT.pack_into(
            reader._map, slot_offset + slot_bytes, transport.SHM_SLOT_MAGIC, frame_b.sequence, len(payload)
        )
        # The header still points at frame A: the previous frame survives the crash, and the
        # half-written successor is not observable through the read protocol.
        assert reader.read_latest() == frame_a
    finally:
        reader.close()
        writer.close()
        writer.unlink()


def test_shm_reuse_rejects_a_file_sized_for_a_different_slot_capacity(tmp_path):
    # Reuse is all-or-nothing: a file created for one slot capacity must never be remapped
    # under another — the constructor's validation rejects it and leaves the foreign file
    # intact for its rightful geometry.
    path = tmp_path / "state.bin"
    first = transport.SharedMemoryStateChannel(path, frame_bytes=500)
    first.close()
    with pytest.raises(transport.O3DEConnectionError, match="has slots of 500 bytes, expected 512"):
        transport.SharedMemoryStateChannel(path, frame_bytes=512)
    assert path.exists()  # the rejected file is left untouched
    second = transport.SharedMemoryStateChannel(path, frame_bytes=500)
    second.close()
    second.unlink()
    assert not path.exists()


def test_shm_write_alternates_the_active_slot_one_zero_one(tmp_path):
    # The writer always fills the slot the header does not point at: over a fresh file
    # (active_slot 0), three writes pin the alternation 1 -> 0 -> 1, each header publish
    # carrying the frame's sequence as write_seq and republishing the geometry verbatim.
    frames = [
        protocol.SceneStateFrame(
            sequence=sequence,
            sim_time=float(sequence),
            objects=(
                protocol.ObjectState(object_id=1, position=(float(sequence), 0.0, 0.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0)),
            ),
        )
        for sequence in (1, 2, 3)
    ]
    path = tmp_path / "state.bin"
    frame_bytes = len(frames[0].encode())
    writer = transport.SharedMemoryStateChannel(path, frame_bytes=frame_bytes)
    try:
        for frame, expected_slot in zip(frames, (1, 0, 1), strict=True):
            writer.write(frame)
            # Read the header the way a peer process would: straight off the file.
            with open(path, "rb") as header_file:
                header = transport.SHM_HEADER_STRUCT.unpack(header_file.read(SHM_HEADER_BYTES))
            assert header[5] == frame.sequence  # write_seq tracks the frame exactly
            assert header[6] == expected_slot  # active_slot alternates 1 -> 0 -> 1
            assert header[3] == frame_bytes  # slot_bytes is republished verbatim
    finally:
        writer.close()
        writer.unlink()


def test_shm_read_latest_reads_slot_geometry_from_the_header(tmp_path):
    # read_latest must take its slot geometry from the file header — the mirror contract — and
    # refuse loudly when the header no longer agrees with this channel's configuration, rather
    # than trusting a layout a foreign writer rewrote.
    frame = protocol.SceneStateFrame(
        sequence=3,
        sim_time=0.5,
        objects=(protocol.ObjectState(object_id=1, position=(1.0, 2.0, 3.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0)),),
    )
    path = tmp_path / "state.bin"
    frame_bytes = len(frame.encode())
    writer = transport.SharedMemoryStateChannel(path, frame_bytes=frame_bytes)
    reader = transport.SharedMemoryStateChannel(path, frame_bytes=frame_bytes)
    try:
        writer.write(frame)
        assert reader.read_latest() == frame
        # Rewrite the header with a foreign slot_bytes, as a second writer with another
        # geometry would leave it: the read must fail, not reinterpret the layout.
        transport.SHM_HEADER_STRUCT.pack_into(
            reader._map,  # noqa: SLF001 - foreign-header injection
            0,
            transport.SHM_STATE_MAGIC,
            transport.SHM_STATE_VERSION,
            STATE_SLOT_COUNT,
            frame_bytes + 16,
            0,
            frame.sequence,
            0,
            0,
        )
        with pytest.raises(transport.O3DEConnectionError, match="foreign writer"):
            reader.read_latest()
    finally:
        reader.close()
        writer.close()
        writer.unlink()


def test_shm_read_latest_discards_a_frame_torn_after_the_payload_slice(tmp_path, monkeypatch):
    # The residual race the class docstring names: one write completes after the reader's
    # header snapshot, and the next one publishes a newer trailer into the reader's slot before
    # the reader re-reads it — the payload the reader sliced is one generation torn. The
    # trailer re-read must discard it, mirroring the hardened C++ reader (Task 1.3).
    frame_a = protocol.SceneStateFrame(
        sequence=5,
        sim_time=1.0,
        objects=(protocol.ObjectState(object_id=1, position=(1.0, 2.0, 3.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0)),),
    )
    frame_b = protocol.SceneStateFrame(
        sequence=6,
        sim_time=1.1,
        objects=(protocol.ObjectState(object_id=2, position=(4.0, 5.0, 6.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0)),),
    )
    path = tmp_path / "state.bin"
    frame_bytes = max(len(frame.encode()) for frame in (frame_a, frame_b))
    writer = transport.SharedMemoryStateChannel(path, frame_bytes=frame_bytes)
    reader = transport.SharedMemoryStateChannel(path, frame_bytes=frame_bytes)
    try:
        writer.write(frame_a)
        assert reader.read_latest() == frame_a  # sanity: the clean read works without the fake
        header = transport.SHM_HEADER_STRUCT.unpack_from(reader._map, 0)  # noqa: SLF001 - race fixture setup
        active_slot, slot_bytes = header[6], header[3]
        trailer_offset = SHM_HEADER_BYTES + active_slot * (slot_bytes + SHM_SLOT_TRAILER_BYTES) + slot_bytes
        real_trailer_struct = transport.SHM_SLOT_TRAILER_STRUCT

        class _MidReadRepublish:
            """Trailer-struct stand-in that republishes the slot right after the first read.

            Its first ``unpack_from`` returns the real, snapshot-consistent values and then
            rewrites the trailer to frame B's sequence — exactly a writer that completed one
            write and is now publishing the next frame's trailer into the reader's slot.
            """

            def __init__(self) -> None:
                self._fired = False

            def unpack_from(self, buffer: Any, offset: int = 0) -> tuple[Any, ...]:
                values = real_trailer_struct.unpack_from(buffer, offset)
                if not self._fired:
                    self._fired = True
                    real_trailer_struct.pack_into(
                        buffer, trailer_offset, transport.SHM_SLOT_MAGIC, frame_b.sequence, len(frame_b.encode())
                    )
                return values

            def __getattr__(self, name: str) -> Any:
                return getattr(real_trailer_struct, name)

        monkeypatch.setattr(transport, "SHM_SLOT_TRAILER_STRUCT", _MidReadRepublish())
        assert reader.read_latest() is None
    finally:
        reader.close()
        writer.close()
        writer.unlink()


def test_recv_rejects_runaway_input_without_a_newline():
    # A peer that never emits a newline must not grow the receive buffer without bound.
    assert transport.MAX_RECV_BUFFER_BYTES == 1024 * 1024
    stub = _OneShotListener(lambda conn: conn.sendall(b"x" * (transport.MAX_RECV_BUFFER_BYTES + 1)))
    channel = transport.ControlChannel(port=stub.port)
    try:
        channel.connect(timeout_s=5.0)
        with pytest.raises(transport.O3DEConnectionError, match="exceeds"):
            channel.recv(timeout_s=5.0)
    finally:
        channel.close()
        stub.close()


def test_send_failure_closes_the_channel_and_leaves_it_inert():
    def consume_then_close(conn: socket.socket) -> None:
        conn.recv(4096)  # consume the handshake request, then let `with conn` close on EOF

    stub = _OneShotListener(consume_then_close)
    channel = transport.ControlChannel(port=stub.port)
    try:
        channel.connect(timeout_s=5.0)
        channel.send({"type": "handshake_request", "protocol_version": protocol.PROTOCOL_VERSION})
        # The peer is gone; a send eventually fails (the first may slip into the dying socket).
        # Once it fails, the channel closes itself: a torn stream must not be reused.
        for _ in range(50):
            try:
                channel.send({"type": "heartbeat"})
            except transport.O3DEConnectionError as error:
                assert "do not reuse" in str(error)
                break
            time.sleep(0.05)
        else:
            pytest.fail("send never failed against a closed peer")
        with pytest.raises(transport.O3DEConnectionError, match="not connected"):
            channel.send({"type": "heartbeat"})
        with pytest.raises(transport.O3DEConnectionError, match="not connected"):
            channel.recv(timeout_s=0.1)
    finally:
        channel.close()
        stub.close()


def test_recv_enforces_the_whole_deadline_against_trickling_input():
    # Input trickling in slower than the deadline but faster than the per-chunk timeout used to
    # stretch one recv indefinitely: every chunk arrived before its own timeout fired. The whole
    # operation deadline must cut the wait off at the caller's budget regardless.
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    stop = threading.Event()

    def trickle() -> None:
        try:
            conn, _address = listener.accept()
        except OSError:
            return
        with conn:
            for _ in range(40):  # ~2 s of one-byte chunks, never a newline
                if stop.is_set():
                    return
                try:
                    conn.sendall(b"x")
                except OSError:
                    return
                time.sleep(0.05)
            stop.wait(5.0)  # hold the connection open: no more bytes, and still no newline

    thread = threading.Thread(target=trickle, daemon=True, name="trickle-stub")
    thread.start()
    channel = transport.ControlChannel(port=listener.getsockname()[1])
    try:
        channel.connect(timeout_s=5.0)
        start = time.monotonic()
        with pytest.raises(transport.O3DEConnectionError, match="Timed out"):
            channel.recv(timeout_s=0.4)
        elapsed = time.monotonic() - start
        # The wait must honor the 0.4 s budget (plus scheduling slack) — not the trickle's pace
        # and not SEND_TIMEOUT_S (10 s).
        assert elapsed >= 0.35, "recv returned before the deadline elapsed"
        assert elapsed < 1.5, f"recv waited {elapsed:.2f} s for a 0.4 s deadline"
    finally:
        channel.close()
        stop.set()
        listener.close()
        thread.join(timeout=2.0)


def test_expand_bindings_for_envs_replicates_env_scoped_objects_only():
    # Objects bound under an /env_<N>/ segment are replicated per env; shared objects (no
    # env segment) are published once, in slot 0, under their canonical names.
    mapping = _example_mapping()
    table = _binding_table()
    shared_name = table[-1][1]
    prim_paths = {canonical: f"/World/envs/env_0/{canonical.replace(':', '/')}" for _s, canonical, _i in table}
    prim_paths[shared_name] = "/World/shared/" + shared_name.replace(":", "/")
    available = {prim_paths[shared_name]}
    for env_id in (0, 3):
        available |= {
            path.replace("/env_0/", f"/env_{env_id}/") for name, path in prim_paths.items() if name != shared_name
        }
    bindings, paths, mirrored = state_publisher.expand_bindings_for_envs(mapping, prim_paths, [0, 3, 3], available)
    assert mirrored == (0, 3)
    count = len(table)
    assert [object_id for _spec, _name, object_id in bindings] == sorted(
        [object_id for _s, _n, object_id in table] + [object_id + count for _s, _n, object_id in table[:-1]]
    )
    names = [name for _spec, name, _object_id in bindings]
    assert names.count(shared_name) == 1
    assert f"{table[0][1]}@env_3" in names
    assert paths[f"{table[0][1]}@env_3"] == prim_paths[table[0][1]].replace("/env_0/", "/env_3/")
    assert set(paths) == set(names)


def test_expand_bindings_for_envs_is_identity_for_env_0_and_rejects_no_env():
    mapping = _example_mapping()
    table = _binding_table()
    prim_paths = {canonical: f"/World/envs/env_0/{canonical.replace(':', '/')}" for _s, canonical, _i in table}
    bindings, paths, mirrored = state_publisher.expand_bindings_for_envs(mapping, prim_paths, [0], ())
    assert bindings == tuple(table)
    assert paths == prim_paths
    assert mirrored == (0,)
    with pytest.raises(ValueError, match="none of the visible environments"):
        state_publisher.expand_bindings_for_envs(mapping, prim_paths, [1, 2], set(prim_paths.values()))
