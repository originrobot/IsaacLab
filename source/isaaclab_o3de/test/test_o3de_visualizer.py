# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless unit tests for the O3DE visualizer backend assembled over ``BaseVisualizer``.

The visualizer is the assembly point of the whole bridge stack: the handshake client
(:mod:`isaaclab_o3de.bridge.client`), the shared-memory state channel and transport
(:mod:`isaaclab_o3de.bridge.transport`), the state publisher
(:mod:`isaaclab_o3de.bridge.state_publisher`), and the scene mapping
(:mod:`isaaclab_o3de.scene_import.robot_mapping`). These tests pin the assembly contracts —
the official ``BaseVisualizer`` lifecycle, the ``load_scene`` payload, the reset ordering
(``scene_reset`` on the wire before the sequence restart becomes observable), the
control-message poll, and the disconnect policy — with no O3DE process in sight:

- :class:`StubSession`/:class:`StubClient` replace the visualizer module's
  ``O3DEBridgeClient`` global (injected with ``monkeypatch``), recording every sent control
  message and serving queued incoming messages to the step poll;
- :class:`FakeProvider` reuses the duck-typed ``test_state_publisher`` pattern (real
  ``create_mapping``/``get_transforms`` semantics over genuine warp arrays) and adds the
  ``num_envs`` member the base visualizer's environment selection reads;
- the shared-memory state channel is real: the visualizer writes frames to a ``tmp_path``
  backing file and the tests read them back through a second channel instance, the same way
  the O3DE mirror reads them.
"""

from __future__ import annotations

import json
import logging
import tempfile
from collections import deque
from pathlib import Path
from typing import Any

import isaaclab_o3de.visualizers.o3de_visualizer as o3de_visualizer
import numpy as np
import pytest
import warp as wp
from isaaclab_o3de.bridge import protocol, state_publisher, transport
from isaaclab_o3de.scene_import import kit_manifest, robot_mapping
from isaaclab_o3de.visualizers import O3DEBackendCfg, O3DEVisualizer

from isaaclab.visualizers import VisualizerCfg

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

EXAMPLE_MAPPING_PATH = Path(robot_mapping.__file__).parent / "mappings" / "franka_table.json"
"""The shipped Franka example scene, the same file ``test_state_publisher`` pins the id table against."""

STATE_HEADER_BYTES = 32
"""Pinned header size; the C++ mirror's ``static_assert`` must agree with this number."""

STATE_SLOT_COUNT = 2
"""Double-buffered slots: the writer alternates while the reader follows ``active_slot``."""

EXPECTED_SLOT_BYTES = 512
"""Slot capacity for the 13-object example frame: 32 + 13 * 36 = 500, aligned up to 512."""


def _example_mapping() -> robot_mapping.RobotMapping:
    """Load the shipped example mapping (13 state objects, 1 static object)."""
    return robot_mapping.load(EXAMPLE_MAPPING_PATH)


def _binding_table() -> list[tuple[robot_mapping.LinkSpec | robot_mapping.ObjectSpec, str, int]]:
    """The example mapping's ``(spec, canonical_name, object_id)`` triples, in ascending id order."""
    return list(_example_mapping().iter_state_objects())


def _short_name(canonical_name: str) -> str:
    """The canonical name's last segment, e.g. ``panda_link0`` for ``robot:franka:panda_link0``."""
    return canonical_name.rsplit(":", 1)[-1]


def _prim_path(canonical_name: str) -> str:
    """Build a unique single-env backend path whose final segment is the canonical short name."""
    kind = "robot" if canonical_name.startswith("robot:") else "props"
    return f"/World/env_0/{kind}/{_short_name(canonical_name)}"


def _pose_for(object_id: int) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Return a distinguishable, float32-exact pose for an object id.

    Every component is a dyadic rational (a multiple of a power of two), so the values survive
    the warp float32 round trip and the wire encode/decode exactly and assert with ``==``.
    """
    position = (float(object_id), object_id * 0.5, -object_id * 0.25)
    quat_xyzw = (object_id * 0.125, 0.25, 0.0, 1.0)
    return position, quat_xyzw


def _expected_objects() -> tuple[protocol.ObjectState, ...]:
    """The exact per-object records a published frame must carry for the example mapping, in id order."""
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
    """Duck-typed stand-in for the scene-data provider, mirroring its mapping semantics.

    Implements exactly the members the stack consumes — the base visualizer's environment
    selection reads ``num_envs``, the publisher reads ``backend.transform_paths``,
    ``create_mapping``/``get_transforms`` mirror the *real* semantics from
    ``scene_data_provider.py`` (source-indexed scatter mapping, ``None`` for an identical
    layout, ``False`` before publication) over genuine warp arrays.

    Args:
        transform_paths: The native publication order.
        poses: Prim path to ``(position, quat_xyzw)`` — the pose of the object each path drives.
    """

    def __init__(self, transform_paths: tuple[str, ...], poses: dict[str, tuple[tuple, tuple]]) -> None:
        self.backend = FakeBackend(transform_paths)
        self.num_envs = 1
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


class StubSession:
    """In-process stand-in for :class:`isaaclab_o3de.bridge.client.O3DESession`.

    Records every sent control message and serves queued incoming messages one per
    ``recv_control`` call; a quiet queue answers with the transport's recv-timeout error so the
    visualizer's poll sees exactly what a silent control channel looks like. ``close`` mirrors
    the real session: idempotent, and it sends exactly one ``shutdown`` while the peer is
    still considered reachable.

    Args:
        incoming: Messages served by ``recv_control``, in order, one per poll.
        fail_recv: Error text raised by every ``recv_control`` call (a non-timeout
            ``O3DEConnectionError``), simulating a dead peer.
        fail_send: Error text raised by every ``send_control`` call, simulating a torn stream.
    """

    def __init__(
        self,
        incoming: tuple[dict[str, Any], ...] = (),
        *,
        fail_recv: str | None = None,
        fail_send: str | None = None,
    ) -> None:
        self.sent: list[dict[str, Any]] = []
        self.incoming: deque[dict[str, Any]] = deque(incoming)
        self.fail_recv = fail_recv
        self.fail_send = fail_send
        self.heartbeat_alive = True
        self.closed = False

    def send_control(self, message: dict[str, Any]) -> None:
        """Record one outgoing control message, or fail like a torn control channel."""
        if self.fail_send is not None:
            raise transport.O3DEConnectionError(self.fail_send)
        self.sent.append(dict(message))

    def recv_control(self, timeout_s: float) -> dict[str, Any]:
        """Serve one queued incoming message, or raise the transport's recv-timeout error."""
        if self.fail_recv is not None:
            raise transport.O3DEConnectionError(self.fail_recv)
        if self.incoming:
            return dict(self.incoming.popleft())
        raise transport.O3DEConnectionError(f"Timed out after {timeout_s} s waiting for a control message from O3DE.")

    def close(self) -> None:
        """Mirror the real session close: idempotent, one ``shutdown`` while the peer is reachable."""
        if self.closed:
            return
        self.closed = True
        if self.heartbeat_alive and self.fail_send is None:
            self.sent.append({"type": "shutdown"})


class StubClient:
    """In-process stand-in for :class:`isaaclab_o3de.bridge.client.O3DEBridgeClient`.

    Args:
        host: The host the visualizer was configured with.
        port: The port the visualizer was configured with.
    """

    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port
        self.session = StubSession()
        self.connected = False
        self.connect_timeout_s: float | None = None
        self.connect_mapping_version: int | None = None

    def connect(self, timeout_s: float, mapping_version: int | None = None) -> StubSession:
        """Hand back the live stub session, recording the connect timeout and mapping version."""
        self.connected = True
        self.connect_timeout_s = timeout_s
        self.connect_mapping_version = mapping_version
        return self.session

    def close(self) -> None:
        """Close the most recent session, like the real client."""
        self.session.close()


class _BridgeStub:
    """Test seam replacing the visualizer module's ``O3DEBridgeClient`` global.

    ``install`` swaps in a factory that constructs :class:`StubClient` instances on demand, so
    the visualizer's own ``O3DEBridgeClient(cfg.host, cfg.port)`` call produces the stub while
    the test still observes the configured host/port/timeout wiring.
    """

    def __init__(self, session: StubSession) -> None:
        self.session = session
        self.clients: list[StubClient] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Swap the module global; the next initialize() constructs stub clients through it."""

        def factory(host: str, port: int) -> StubClient:
            client = StubClient(host, port)
            client.session = self.session
            self.clients.append(client)
            return client

        monkeypatch.setattr(o3de_visualizer, "O3DEBridgeClient", factory)

    @property
    def client(self) -> StubClient:
        """The client the visualizer constructed (the only one, in these tests)."""
        assert len(self.clients) == 1, "the visualizer must construct exactly one bridge client"
        return self.clients[0]


def _standard_backend_paths() -> tuple[str, ...]:
    """One unique single-env path per state object, in the binding's id order."""
    return tuple(_prim_path(canonical) for _spec, canonical, _object_id in _binding_table())


def _standard_poses() -> dict[str, tuple[tuple, tuple]]:
    """The pose of the object each standard backend path drives, keyed by path."""
    return {_prim_path(canonical): _pose_for(object_id) for _spec, canonical, object_id in _binding_table()}


_UNSET = object()
"""Sentinel separating "no shm_path argument" from an explicit ``None`` in the builder below."""


class FakeSim:
    """Duck-typed SimulationContext for the 45 ``initialize(sim, *, cameras=)`` contract."""

    def __init__(self, provider: object | None) -> None:
        self._provider = provider

    def get_scene_data_provider(self) -> object | None:
        return self._provider

    def get_or_create_backend(self, *args: object, **kwargs: object) -> object:
        raise AssertionError("kitless O3DE initialize(cameras=[]) must not create image views")


_VIZ_SHARED_KEYS = frozenset({"max_visible_envs", "visible_env_indices", "randomly_sample_visible_envs"})


def _visualizer_cfg(**kwargs: Any) -> VisualizerCfg:
    """Build ``VisualizerCfg(backend=O3DEBackendCfg(...))``.

    Environment-selection fields live on the shared ``VisualizerCfg`` in isaaclab 45,
    not on the O3DE backend config.
    """
    shared = {key: kwargs.pop(key) for key in list(kwargs) if key in _VIZ_SHARED_KEYS}
    return VisualizerCfg(backend=O3DEBackendCfg(**kwargs), **shared)


def _initialize(visualizer: O3DEVisualizer, provider: object | None) -> None:
    """Call the 45 initialize contract. O3DE is not a camera renderer, so cameras is empty."""
    visualizer.initialize(FakeSim(provider), cameras=[])



def _build_visualizer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    backend_paths: tuple[str, ...] | None = None,
    poses: dict[str, tuple[tuple, tuple]] | None = None,
    overrides: dict[str, str] | None = None,
    incoming: tuple[dict[str, Any], ...] = (),
    shm_path: Any = _UNSET,
    auto_frame_camera: bool | None = None,
) -> tuple[O3DEVisualizer, _BridgeStub]:
    """Build a visualizer over the example mapping, a stub bridge, and a real tmp-file channel.

    Args:
        monkeypatch: The test's patcher; the bridge stub is installed on it.
        tmp_path: Per-test directory for the shared-memory backing file.
        backend_paths: Native publication order; defaults to the standard single-env layout.
        poses: Path-keyed poses; defaults to the standard table over the standard paths.
        overrides: ``cfg.prim_path_overrides`` (canonical name -> full prim path).
        incoming: Messages the stub session serves to the step poll, in order.
        shm_path: ``cfg.shm_path``; the sentinel default uses a file inside ``tmp_path``, and
            an explicit ``None`` passes the cfg default (the system temp directory) through.

    Returns:
        The initialized visualizer and the installed bridge stub.
    """
    stub = _BridgeStub(StubSession(incoming))
    stub.install(monkeypatch)
    paths = _standard_backend_paths() if backend_paths is None else backend_paths
    pose_table = _standard_poses() if poses is None else poses
    cfg = _visualizer_cfg(
        host="stub-host",
        port=7433,
        shm_path=str(tmp_path / "state.bin") if shm_path is _UNSET else shm_path,
        prim_path_overrides=overrides,
        connect_timeout_s=0.25,
        **({} if auto_frame_camera is None else {"auto_frame_camera": auto_frame_camera}),
    )
    provider = FakeProvider(tuple(paths), pose_table)
    visualizer = O3DEVisualizer(cfg)
    _initialize(visualizer, provider)
    return visualizer, stub


def _expected_load_scene(shm_path: str) -> dict[str, Any]:
    """The exact ``load_scene`` message the visualizer must send for the example mapping."""
    return state_publisher.build_load_scene_message(
        _example_mapping(),
        {"path": shm_path, "header_bytes": STATE_HEADER_BYTES, "slots": STATE_SLOT_COUNT, "slot_bytes": 512},
    )


def _open_reader(path: Path) -> transport.SharedMemoryStateChannel:
    """Open a second channel over the visualizer's backing file, the way the O3DE mirror does."""
    return transport.SharedMemoryStateChannel(path, frame_bytes=EXPECTED_SLOT_BYTES)


def test_initialize_connects_and_sends_the_prebuilt_load_scene(monkeypatch, tmp_path):
    # initialize() connects through cfg's host/port/timeout, then ships exactly one message:
    # the fully pre-resolved load_scene table — 13 objects with ascending ids, 1 static, and
    # the real shared-memory layout block, identical to build_load_scene_message's output.
    visualizer, stub = _build_visualizer(monkeypatch, tmp_path)
    assert stub.client.connected
    assert stub.client.host == "stub-host"
    assert stub.client.port == 7433
    assert stub.client.connect_timeout_s == 0.25
    assert stub.client.connect_mapping_version == robot_mapping.MAPPING_VERSION
    shm_path = str(tmp_path / "state.bin")
    expected = _expected_load_scene(shm_path)
    assert stub.session.sent == [expected]
    message = stub.session.sent[0]
    assert message["scene_id"] == "franka_table"
    assert len(message["objects"]) == 13
    assert [entry["id"] for entry in message["objects"]] == list(range(1, 14))
    assert len(message["statics"]) == 1
    assert message["shm"] == {
        "path": shm_path,
        "header_bytes": STATE_HEADER_BYTES,
        "slots": STATE_SLOT_COUNT,
        "slot_bytes": EXPECTED_SLOT_BYTES,
    }
    assert visualizer.is_initialized
    assert visualizer.is_running()
    visualizer.close()


def test_step_publishes_id_ordered_frames_into_shared_memory(monkeypatch, tmp_path):
    # Each step pulls the provider's transforms and writes one frame into the shared-memory
    # channel: sequence advances, all 13 objects ride in ascending id order with the poses of
    # the paths their canonical names resolved to.
    visualizer, _stub = _build_visualizer(monkeypatch, tmp_path)
    reader = _open_reader(tmp_path / "state.bin")
    try:
        assert reader.read_latest() is None  # nothing published before the first step
        visualizer.step(1 / 60)
        frame = reader.read_latest()
        assert frame is not None
        assert frame.sequence == 1
        assert len(frame.objects) == 13
        assert frame.objects == _expected_objects()
        assert [state.object_id for state in frame.objects] == list(range(1, 14))
        visualizer.step(1 / 60)
        frame = reader.read_latest()
        assert frame is not None
        assert frame.sequence == 2
        assert len(frame.objects) == 13  # the object count holds while the sequence advances
    finally:
        reader.close()
        visualizer.close()


def test_step_accumulates_sim_time_with_monotonic_sequence(monkeypatch, tmp_path):
    # The visualizer's _sim_time accumulator stamps every frame: three steps of dt=0.5 produce
    # sequences 1..3 stamped 0.5, 1.0, 1.5 — the wire's f64 sim_time is not the wall clock.
    visualizer, _stub = _build_visualizer(monkeypatch, tmp_path)
    reader = _open_reader(tmp_path / "state.bin")
    try:
        for expected_sequence in (1, 2, 3):
            visualizer.step(0.5)
            frame = reader.read_latest()
            assert frame is not None
            assert frame.sequence == expected_sequence
            assert frame.sim_time == expected_sequence * 0.5
        assert visualizer._sim_time == 1.5  # the accumulator the stamps come from
    finally:
        reader.close()
        visualizer.close()


def test_close_is_idempotent_and_sends_exactly_one_shutdown(monkeypatch, tmp_path):
    # close() is idempotent: the first call sends exactly one shutdown and tears the session
    # down; the second call is a no-op. A closed visualizer stops reporting itself as running
    # and its step() quietly publishes nothing.
    visualizer, stub = _build_visualizer(monkeypatch, tmp_path)
    reader = _open_reader(tmp_path / "state.bin")
    try:
        visualizer.step(1 / 60)
        visualizer.close()
        visualizer.close()
        shutdowns = [message for message in stub.session.sent if message.get("type") == "shutdown"]
        assert len(shutdowns) == 1
        assert stub.session.closed
        assert not visualizer.is_running()
        assert visualizer.is_closed
        visualizer.step(1 / 60)  # a closed visualizer must not raise or publish
        frame = reader.read_latest()
        assert frame is not None
        assert frame.sequence == 1  # the pre-close frame is the newest one on record
    finally:
        reader.close()


def test_initialize_binds_the_scene_data_provider_and_close_releases_it(monkeypatch, tmp_path):
    # 45 contract: initialize(sim, *, cameras=) stores the SimulationContext on the base
    # class; the provider is reached through sim.get_scene_data_provider(). close() must
    # call super().close() so _sim is released and is_closed is set.
    visualizer, _stub = _build_visualizer(monkeypatch, tmp_path)
    sim = visualizer._sim
    assert sim is not None
    provider = sim.get_scene_data_provider()
    assert isinstance(provider, FakeProvider)
    assert visualizer.get_visualized_env_ids() is None  # no visible-env cfg: all envs
    visualizer.close()
    assert visualizer._sim is None
    assert visualizer.is_closed


def test_initialize_rejects_a_missing_scene_data_provider(monkeypatch, tmp_path):
    # Without a provider there is nothing to mirror: initialize() fails before connecting.
    stub = _BridgeStub(StubSession(()))
    stub.install(monkeypatch)
    visualizer = O3DEVisualizer(_visualizer_cfg(shm_path=str(tmp_path / "state.bin")))
    with pytest.raises(RuntimeError, match="requires a scene_data_provider"):
        _initialize(visualizer, None)
    assert not visualizer.is_initialized
    assert stub.clients == []


def test_reset_sends_scene_reset_before_the_sequence_restarts(monkeypatch, tmp_path):
    # The reset ordering contract: reset() puts scene_reset on the wire while the newest frame
    # on record is still the pre-reset one, and only then restarts the publisher — so the next
    # step publishes sequence 1 again and the O3DE side's cleared sequence gate accepts it.
    visualizer, stub = _build_visualizer(monkeypatch, tmp_path, auto_frame_camera=False)
    reader = _open_reader(tmp_path / "state.bin")
    try:
        for _ in range(3):
            visualizer.step(0.1)
        assert reader.read_latest() is not None
        assert reader.read_latest().sequence == 3
        visualizer.reset()
        # The control message is already on the wire, and nothing sequence-zeroed is: the
        # newest frame on record is still the pre-reset sequence 3.
        assert stub.session.sent == [_expected_load_scene(str(tmp_path / "state.bin")), {"type": "scene_reset"}]
        assert reader.read_latest() is not None
        assert reader.read_latest().sequence == 3
        visualizer.step(0.1)
        frame = reader.read_latest()
        assert frame is not None
        assert frame.sequence == 1  # the publisher restarted; the gate was cleared first
        # A soft reset clears the gate the same way in P1: both entry paths restart the stream.
        visualizer.reset(soft=True)
        assert [message for message in stub.session.sent if message.get("type") == "scene_reset"] == [
            {"type": "scene_reset"},
            {"type": "scene_reset"},
        ]
        visualizer.step(0.1)
        frame = reader.read_latest()
        assert frame is not None
        assert frame.sequence == 1
    finally:
        reader.close()
        visualizer.close()


def test_control_polling_applies_pause_reset_and_camera_view_messages(monkeypatch, tmp_path):
    # Each step drains at most one control message: pause sets the flag both pause queries
    # read, reset_request arms the base class's consume-once reset flag, and set_camera_view
    # applies its eye/target through the visualizer's own camera API — storing it and
    # forwarding it to the O3DE viewport. A quiet channel is silent, not an error.
    incoming = (
        {"type": "pause", "value": True},
        {"type": "pause", "value": False},
        {"type": "reset_request"},
        {"type": "set_camera_view", "eye": [1.0, 2.0, 3.0], "target": [4.0, 5.0, 6.0]},
    )
    visualizer, stub = _build_visualizer(monkeypatch, tmp_path, incoming=incoming, auto_frame_camera=False)
    try:
        assert not visualizer.is_training_paused()
        assert not visualizer.is_rendering_paused()
        assert not visualizer.is_reset_requested()
        visualizer.step(1 / 60)  # drains the pause(True) message
        assert visualizer.is_training_paused()
        assert visualizer.is_rendering_paused()  # P1: one pause button, both queries answer it
        visualizer.step(1 / 60)  # drains the pause(False) message
        assert not visualizer.is_training_paused()
        assert not visualizer.is_rendering_paused()
        visualizer.step(1 / 60)  # drains the reset_request message
        assert visualizer.is_reset_requested()
        assert visualizer.consume_reset_request()  # consumed exactly once
        assert not visualizer.is_reset_requested()
        assert not visualizer.consume_reset_request()
        visualizer.step(1 / 60)  # drains the set_camera_view message
        assert visualizer._camera_view == ((1.0, 2.0, 3.0), (4.0, 5.0, 6.0))
        assert stub.session.sent == [
            _expected_load_scene(str(tmp_path / "state.bin")),
            {"type": "set_camera_view", "eye": [1.0, 2.0, 3.0], "target": [4.0, 5.0, 6.0]},
        ]
        visualizer.step(1 / 60)  # quiet channel: the poll stays silent and changes nothing
        assert visualizer.is_running()
        assert stub.session.sent[-1]["type"] == "set_camera_view"
    finally:
        visualizer.close()


def test_step_marks_the_bridge_dead_when_the_control_channel_disconnects(monkeypatch, tmp_path, caplog):
    # A genuine recv failure (not a quiet-channel timeout) during step() must not raise: the
    # visualizer logs it, stops reporting itself as running, and never publishes again. The
    # quiet-channel timeout on the step before proves the poll does not mistake silence for
    # death.
    visualizer, stub = _build_visualizer(monkeypatch, tmp_path)
    reader = _open_reader(tmp_path / "state.bin")
    try:
        visualizer.step(1 / 60)  # quiet poll: the recv timeout stays silent
        assert visualizer.is_running()
        assert reader.read_latest() is not None
        assert reader.read_latest().sequence == 1
        stub.session.fail_recv = "O3DE closed the control connection at 127.0.0.1:7432."
        with caplog.at_level(logging.WARNING):
            visualizer.step(1 / 60)  # dead peer: absorbed, logged, and never re-raised
        assert not visualizer.is_running()
        assert any(record.levelno == logging.WARNING and "bridge" in record.getMessage() for record in caplog.records)
        visualizer.step(1 / 60)  # a dead bridge steps quietly; no auto-reconnect, no publish
        frame = reader.read_latest()
        assert frame is not None
        assert frame.sequence == 1  # nothing was published after the disconnect
    finally:
        reader.close()
        visualizer.close()


def test_step_marks_substring_timeouts_from_a_dead_connection_as_disconnects(monkeypatch, tmp_path, caplog):
    # The marker's words ride inside genuine disconnects: Linux spells a non-local connection
    # death "[Errno 110] Connection timed out", which contains "timed out" but is a dead peer,
    # not a quiet channel. The poll classifies by prefix — only the transport's own
    # "Timed out after ..." messages are silence — so this step absorbs, logs, and stops the
    # bridge instead of mistaking the death for a quiet poll.
    visualizer, stub = _build_visualizer(monkeypatch, tmp_path)
    reader = _open_reader(tmp_path / "state.bin")
    try:
        visualizer.step(1 / 60)  # quiet poll: the recv timeout stays silent
        assert visualizer.is_running()
        assert reader.read_latest() is not None
        assert reader.read_latest().sequence == 1
        stub.session.fail_recv = "Control-channel receive from 127.0.0.1:7432 failed: [Errno 110] Connection timed out."
        with caplog.at_level(logging.WARNING):
            visualizer.step(1 / 60)  # errno-110 recv failure: a disconnect, not silence
        assert not visualizer.is_running()
        assert any(record.levelno == logging.WARNING and "bridge" in record.getMessage() for record in caplog.records)
        visualizer.step(1 / 60)  # a dead bridge steps quietly; no auto-reconnect, no publish
        frame = reader.read_latest()
        assert frame is not None
        assert frame.sequence == 1  # nothing was published after the disconnect
    finally:
        reader.close()
        visualizer.close()


def test_send_failures_mark_the_bridge_dead_without_raising(monkeypatch, tmp_path):
    # A torn control channel surfaces on the send side too — reset()'s scene_reset and
    # set_camera_view()'s forward both absorb O3DEConnectionError, log it, and mark the bridge
    # dead instead of raising into the caller.
    visualizer, stub = _build_visualizer(monkeypatch, tmp_path)
    stub.session.fail_send = "Control-channel send to 127.0.0.1:7432 failed: the stream may be torn."
    visualizer.reset()  # the scene_reset send fails; the caller still gets no exception
    assert not visualizer.is_running()
    visualizer.set_camera_view((9.0, 9.0, 9.0), (0.0, 0.0, 0.0))  # dead bridge: stored, not sent
    assert visualizer._camera_view == ((9.0, 9.0, 9.0), (0.0, 0.0, 0.0))
    visualizer.step(1 / 60)  # a dead bridge steps quietly
    assert not visualizer.is_running()
    assert [message for message in stub.session.sent if message.get("type") == "shutdown"] == []
    visualizer.close()

    # The same policy holds when the first failing send is the camera forward itself.
    visualizer, stub = _build_visualizer(monkeypatch, tmp_path)
    stub.session.fail_send = "Control-channel send to 127.0.0.1:7432 failed: the stream may be torn."
    visualizer.set_camera_view((1.0, 2.0, 3.0), (0.0, 0.0, 0.0))
    assert not visualizer.is_running()
    assert visualizer._camera_view == ((1.0, 2.0, 3.0), (0.0, 0.0, 0.0))
    visualizer.close()


def test_prim_suffix_resolution_pins_env_variants_to_env_0(monkeypatch, tmp_path):
    # Multi-environment backends publish one path per environment per object, differing only
    # in the /env_<N>/ segment: those are the same object seen once per environment, and the
    # resolver pins the env_0 copy (the standard single-view convention) instead of reporting
    # an ambiguity the user cannot act on. The extra env_1 variant changes nothing else: the
    # shipped load_scene keeps its 13 objects, ids, and env_0 bindings.
    second_env_path = "/World/env_1/robot/panda_link0"
    backend_paths = (*_standard_backend_paths(), second_env_path)
    stub = _BridgeStub(StubSession())
    stub.install(monkeypatch)
    cfg = _visualizer_cfg(host="stub-host", port=7433, shm_path=str(tmp_path / "state.bin"))
    visualizer = O3DEVisualizer(cfg)
    _initialize(visualizer, FakeProvider(backend_paths, _standard_poses()))
    shm_path = str(tmp_path / "state.bin")
    assert stub.session.sent == [_expected_load_scene(shm_path)]
    assert visualizer.is_initialized
    assert visualizer.is_running()
    visualizer.close()


def test_prim_suffix_resolution_rejects_non_env_ambiguous_matches(monkeypatch, tmp_path):
    # Two backend paths ending in the same short name that are NOT per-environment copies of
    # one object (no /env_<N>/ variant relation) stay a genuine ambiguity: initialize() fails
    # with the canonical name, both candidates, and the prim_path_overrides escape hatch in
    # the message — and it fails before any connection is attempted.
    duplicate_path = "/World/other_props/cube_a"
    backend_paths = (*_standard_backend_paths(), duplicate_path)
    stub = _BridgeStub(StubSession())
    stub.install(monkeypatch)
    cfg = _visualizer_cfg(host="stub-host", port=7433, shm_path=str(tmp_path / "state.bin"))
    visualizer = O3DEVisualizer(cfg)
    with pytest.raises(ValueError) as excinfo:
        _initialize(visualizer, FakeProvider(backend_paths, _standard_poses()))
    text = str(excinfo.value)
    assert "dynamic:cube_a" in text
    assert "cube_a" in text
    assert _prim_path("dynamic:cube_a") in text
    assert duplicate_path in text
    assert "prim_path_overrides" in text
    assert stub.clients == []  # resolution fails before any bridge connection is attempted
    assert not visualizer.is_initialized
    assert not visualizer.is_running()


def test_prim_suffix_resolution_rejects_missing_bindings(monkeypatch, tmp_path):
    # A binding whose short name matches nothing in the backend's transform paths fails
    # initialize() loudly — no silent half-sync — naming the canonical name and what the
    # backend actually publishes. The explicit mapping_resource pin is part of the contract
    # under the "auto" default: this scene drops franka_table.json's cube_a from coverage,
    # so auto-matching would decline the file and auto-build a mapping that never fails —
    # the fail-fast path is exactly what an explicit file name must keep.
    paths = list(_standard_backend_paths())
    missing_canonical = "dynamic:cube_a"
    paths.remove(_prim_path(missing_canonical))
    paths.append("/World/env_0/props/cube_b")  # the backend publishes a differently named cube
    backend_paths = tuple(paths)
    stub = _BridgeStub(StubSession())
    stub.install(monkeypatch)
    cfg = _visualizer_cfg(
        host="stub-host", port=7433, shm_path=str(tmp_path / "state.bin"), mapping_resource="franka_table.json"
    )
    visualizer = O3DEVisualizer(cfg)
    with pytest.raises(ValueError) as excinfo:
        _initialize(visualizer, FakeProvider(backend_paths, {}))
    text = str(excinfo.value)
    assert missing_canonical in text
    assert "cube_a" in text
    assert "prim_path_overrides" in text
    assert "/World/env_0/props/cube_b" in text  # the available-path listing names the near miss
    assert stub.clients == []
    assert not visualizer.is_initialized


def test_prim_path_overrides_resolve_ambiguity_and_pin_exact_paths(monkeypatch, tmp_path):
    # prim_path_overrides (canonical name -> full prim path) bypass the suffix match: with two
    # same-suffix paths in the backend, the pinned one wins and the published pose proves the
    # frame came from the pinned path, not its twin.
    pinned_path = _prim_path("robot:franka:panda_link0")
    twin_path = "/World/env_1/robot/panda_link0"
    backend_paths = (*_standard_backend_paths(), twin_path)
    poses = _standard_poses()
    panda_link0_id = next(
        object_id for _spec, canonical, object_id in _binding_table() if canonical == "robot:franka:panda_link0"
    )
    position, quat_xyzw = _pose_for(panda_link0_id)
    # The twin carries a distinguishable pose so a wrong binding cannot pass unnoticed.
    poses[twin_path] = ((position[0] + 100.0, position[1] + 100.0, position[2] + 100.0), quat_xyzw)
    visualizer, _stub = _build_visualizer(
        monkeypatch,
        tmp_path,
        backend_paths=backend_paths,
        poses=poses,
        overrides={"robot:franka:panda_link0": pinned_path},
    )
    reader = _open_reader(tmp_path / "state.bin")
    try:
        assert visualizer.is_running()
        visualizer.step(1 / 60)
        frame = reader.read_latest()
        assert frame is not None
        pinned_state = next(state for state in frame.objects if state.object_id == panda_link0_id)
        assert pinned_state.position == position  # the pinned path's pose, not the twin's
    finally:
        reader.close()
        visualizer.close()


def test_prim_path_overrides_reject_unknown_canonical_names(monkeypatch, tmp_path):
    # An override for a canonical name the mapping does not carry is a configuration bug:
    # initialize() fails before any resolution or connection, naming the stray key.
    stub = _BridgeStub(StubSession())
    stub.install(monkeypatch)
    cfg = _visualizer_cfg(
        host="stub-host",
        port=7433,
        shm_path=str(tmp_path / "state.bin"),
        prim_path_overrides={"dynamic:ghost": "/World/env_0/props/ghost"},
    )
    visualizer = O3DEVisualizer(cfg)
    with pytest.raises(ValueError) as excinfo:
        _initialize(visualizer, FakeProvider(_standard_backend_paths(), _standard_poses()))
    text = str(excinfo.value)
    assert "dynamic:ghost" in text
    assert "prim_path_overrides" in text
    assert stub.clients == []
    assert not visualizer.is_initialized


def test_default_shm_path_falls_back_to_the_system_temp_directory(monkeypatch, tmp_path):
    # A cfg.shm_path of None places the state-channel backing file in the system temp
    # directory under the name derived from the mapping's resolved identity, and that path
    # is what load_scene advertises. The default mapping_resource is "auto" and the
    # standard fixture's backend publishes exactly the shipped example's 13 short names, so
    # the resolver matches franka_table.json and the derived stem is its file stem. The stem
    # is the capacity partition key (see _default_shm_path): one default file is shared only
    # by mappings whose slot capacities agree, so a scene switch never reopens a file sized
    # for another mapping.
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    visualizer, stub = _build_visualizer(monkeypatch, tmp_path, shm_path=None)
    try:
        expected_default = str(tmp_path / "isaaclab_o3de_state_franka_table.bin")
        assert stub.session.sent == [_expected_load_scene(expected_default)]
        assert Path(expected_default).exists()
    finally:
        visualizer.close()


def test_default_shm_path_partitions_auto_scenes_by_capacity():
    # The auto-mode regression the derivation must pin: capacity is a pure function of the
    # state-object count (32-byte header + 36/record, 512-aligned), so the count is exactly
    # the partition key — two auto-built scenes with different object counts resolve to
    # different default state files (no shared file for a larger scene to reject), and
    # same-count scenes may share one file safely (identical capacity, layout validates).
    from types import SimpleNamespace

    from isaaclab_o3de.scene_import import auto_mapping

    def _auto_built_mapping(object_count: int) -> robot_mapping.RobotMapping:
        paths = tuple(f"/World/envs/env_0/Robot/link_{index:02d}" for index in range(object_count))
        data, _prim_paths = auto_mapping.build_auto_mapping_dict(
            paths, {}, SimpleNamespace(terrain=None, rigid_objects={})
        )
        return auto_mapping.parse_mapping(data)

    small = _auto_built_mapping(3)
    large = _auto_built_mapping(17)
    small_path = o3de_visualizer._default_shm_path("auto", small)
    large_path = o3de_visualizer._default_shm_path("auto", large)
    assert small_path != large_path
    assert small_path.name == "isaaclab_o3de_state_auto_3.bin"
    assert large_path.name == "isaaclab_o3de_state_auto_17.bin"
    # Same count, same capacity: same-count auto scenes share one file by design.
    assert o3de_visualizer._default_shm_path("auto", _auto_built_mapping(3)) == small_path
    # File-sourced mappings keep their historical file-stem names.
    file_sourced = o3de_visualizer._default_shm_path("a1_locomotion.json", small)
    assert file_sourced.name == "isaaclab_o3de_state_a1_locomotion.bin"


def test_mapping_resource_env_var_overrides_default(monkeypatch):
    """O3DE_MAPPING_RESOURCE overrides the shipped mapping at cfg construction time."""
    from isaaclab_o3de.visualizers import O3DEBackendCfg, o3de_visualizer_cfg

    assert O3DEBackendCfg().mapping_resource == "auto"
    monkeypatch.setenv(o3de_visualizer_cfg.MAPPING_RESOURCE_ENV_VAR, "a1_locomotion.json")
    assert O3DEBackendCfg().mapping_resource == "a1_locomotion.json"
    monkeypatch.delenv(o3de_visualizer_cfg.MAPPING_RESOURCE_ENV_VAR)
    assert O3DEBackendCfg().mapping_resource == "auto"


def test_first_publish_auto_frames_the_o3de_camera(monkeypatch, tmp_path):
    # After the first published frame the visualizer aims the O3DE viewport at the scene
    # (mean object position + a fixed 3/4 offset), once; the second step adds no more
    # set_camera_view messages. The frame the stub provider drives makes the mean of
    # _pose_for's positions the look-at.
    visualizer, stub = _build_visualizer(monkeypatch, tmp_path)
    try:
        before = [m for m in stub.session.sent if m["type"] == "set_camera_view"]
        assert before == []
        visualizer.step(1 / 60)
        framing = [m for m in stub.session.sent if m["type"] == "set_camera_view"]
        assert len(framing) == 1
        expected_objects = _expected_objects()
        count = len(expected_objects)
        mean = [0.0, 0.0, 0.0]
        for state in expected_objects:
            for axis in range(3):
                mean[axis] += state.position[axis]
        lookat = tuple(value / count for value in mean)
        assert framing[0]["target"] == list(lookat)
        assert framing[0]["eye"] == [lookat[0] + 2.5, lookat[1] - 2.5, lookat[2] + 1.5]
        visualizer.step(1 / 60)
        assert len([m for m in stub.session.sent if m["type"] == "set_camera_view"]) == 1
    finally:
        visualizer.close()


def test_auto_frame_disabled_sends_no_camera_message(monkeypatch, tmp_path):
    visualizer, stub = _build_visualizer(monkeypatch, tmp_path, auto_frame_camera=False)
    try:
        visualizer.step(1 / 60)
        visualizer.step(1 / 60)
        assert [m for m in stub.session.sent if m["type"] == "set_camera_view"] == []
    finally:
        visualizer.close()


ENV_POSE_OFFSET = 16.0
"""Per-env x offset of the multi-env fixture's poses (float32-exact), so env copies are distinguishable."""


def _env_path(path: str, env_id: int) -> str:
    """The env_<env_id> copy of a standard env_0 backend path."""
    return path.replace("/env_0/", f"/env_{env_id}/", 1)


def _multi_env_provider(env_ids: tuple[int, ...], num_envs: int | None = None) -> FakeProvider:
    """A provider publishing the standard objects once per env in ``env_ids``, each env shifted along x."""
    paths: list[str] = []
    poses: dict[str, tuple[tuple, tuple]] = {}
    for env_id in env_ids:
        for path, (position, quat_xyzw) in _standard_poses().items():
            env_path = _env_path(path, env_id)
            paths.append(env_path)
            poses[env_path] = ((position[0] + env_id * ENV_POSE_OFFSET, position[1], position[2]), quat_xyzw)
    provider = FakeProvider(tuple(paths), poses)
    provider.num_envs = len(env_ids) if num_envs is None else num_envs
    return provider


def _init_multi_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider: FakeProvider, **cfg_kwargs: Any
) -> tuple[O3DEVisualizer, _BridgeStub]:
    stub = _BridgeStub(StubSession())
    stub.install(monkeypatch)
    cfg_kwargs.setdefault("shm_path", str(tmp_path / "state.bin"))
    cfg = _visualizer_cfg(host="stub-host", port=7433, connect_timeout_s=0.25, **cfg_kwargs)
    visualizer = O3DEVisualizer(cfg)
    _initialize(visualizer, provider)
    return visualizer, stub


def test_multi_env_scene_mirrors_every_visible_env(monkeypatch, tmp_path):
    # PTC-14: only env_0 reached O3DE. Every visible env now gets its own copy of each
    # env-scoped object: slot s adds s * 13 to the base ids, names carry an @env_<k> suffix,
    # each copy binds its own env's path, and the channel is sized for all the copies.
    visualizer, stub = _init_multi_env(monkeypatch, tmp_path, _multi_env_provider((0, 1, 2)), auto_frame_camera=False)
    table = _binding_table()
    count = len(table)
    try:
        (load_scene,) = stub.session.sent
        objects = load_scene["objects"]
        assert len(objects) == 3 * count
        expected_pairs = [
            (f"{canonical}@env_{env_id}", object_id + slot * count)
            for slot, env_id in enumerate((0, 1, 2))
            for _spec, canonical, object_id in table
        ]
        assert [(entry["name"], entry["id"]) for entry in objects] == expected_pairs
        assert [entry["id"] for entry in objects] == list(range(1, 3 * count + 1))
        # 32 + 39 * 36 = 1436 bytes, aligned up to 1536.
        assert load_scene["shm"]["slot_bytes"] == 1536
        assert load_scene["statics"] == _expected_load_scene("unused")["statics"]
        visualizer.step(1 / 60)
        reader = transport.SharedMemoryStateChannel(tmp_path / "state.bin", frame_bytes=1536)
        try:
            frame = reader.read_latest()
        finally:
            reader.close()
        assert frame is not None
        assert len(frame.objects) == 3 * count
        for slot in range(3):
            for _spec, _canonical, object_id in table:
                state = frame.objects[slot * count + object_id - 1]
                assert state.object_id == object_id + slot * count
                position, _quat = _pose_for(object_id)
                assert state.position == (position[0] + slot * ENV_POSE_OFFSET, position[1], position[2])
                assert state.flags == protocol.FLAG_VISIBLE
    finally:
        visualizer.close()


def test_multi_env_selection_honors_max_visible_envs_and_visible_env_indices(monkeypatch, tmp_path):
    provider = _multi_env_provider((0, 1, 2, 3))
    count = len(_binding_table())
    capped, stub = _init_multi_env(monkeypatch, tmp_path, provider, max_visible_envs=2, randomly_sample_visible_envs=False, auto_frame_camera=False)
    try:
        names = [entry["name"] for entry in stub.session.sent[0]["objects"]]
        assert len(names) == 2 * count
        assert {name.rsplit("@", 1)[1] for name in names} == {"env_0", "env_1"}
    finally:
        capped.close()
    # An explicit single env other than env 0 binds that env's paths under the base ids.
    picked, stub = _init_multi_env(
        monkeypatch,
        tmp_path,
        provider,
        visible_env_indices=[2],
        shm_path=str(tmp_path / "picked.bin"),
        auto_frame_camera=False,
    )
    try:
        objects = stub.session.sent[0]["objects"]
        assert [entry["id"] for entry in objects] == list(range(1, count + 1))
        assert all(entry["name"].endswith("@env_2") for entry in objects)
        picked.step(1 / 60)
        reader = _open_reader(tmp_path / "picked.bin")
        try:
            frame = reader.read_latest()
        finally:
            reader.close()
        assert frame is not None
        assert frame.objects[0].position[0] == _pose_for(1)[0][0] + 2 * ENV_POSE_OFFSET
    finally:
        picked.close()


def test_single_env_selection_keeps_the_mapping_payload(monkeypatch, tmp_path):
    # max_visible_envs=1 on a multi-env backend mirrors env_0 exactly as before: the
    # mapping's own names and ids, so the single-env load_scene payload is unchanged.
    visualizer, stub = _init_multi_env(
        monkeypatch, tmp_path, _multi_env_provider((0, 1, 2)), max_visible_envs=1, randomly_sample_visible_envs=False, auto_frame_camera=False
    )
    try:
        assert stub.session.sent == [_expected_load_scene(str(tmp_path / "state.bin"))]
    finally:
        visualizer.close()


def test_multi_env_skips_envs_the_backend_does_not_publish(monkeypatch, tmp_path, caplog):
    # num_envs says 3, but env_2's bodies are not published: that env is skipped with a
    # warning instead of half-mirrored, and the remaining envs keep contiguous slots.
    provider = _multi_env_provider((0, 1), num_envs=3)
    with caplog.at_level(logging.WARNING, logger=state_publisher.__name__):
        visualizer, stub = _init_multi_env(monkeypatch, tmp_path, provider, auto_frame_camera=False)
    try:
        objects = stub.session.sent[0]["objects"]
        assert len(objects) == 2 * len(_binding_table())
        assert visualizer._mirrored_env_ids == (0, 1)
        assert any("Skipping env 2" in record.getMessage() for record in caplog.records)
    finally:
        visualizer.close()


def test_multi_env_default_shm_path_partitions_by_published_count(monkeypatch, tmp_path):
    # The default state file keeps "same path, same capacity" when env copies grow the frame.
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    visualizer, stub = _init_multi_env(
        monkeypatch, tmp_path, _multi_env_provider((0, 1)), shm_path=None, auto_frame_camera=False
    )
    try:
        count = 2 * len(_binding_table())
        assert stub.session.sent[0]["shm"]["path"] == str(tmp_path / f"isaaclab_o3de_state_franka_table_{count}.bin")
    finally:
        visualizer.close()


def test_auto_frame_targets_the_first_mirrored_env(monkeypatch, tmp_path):
    # With several envs mirrored, the one-shot camera aims at env_0's objects, not at the
    # centroid of the env grid (which can sit between robots).
    visualizer, stub = _init_multi_env(monkeypatch, tmp_path, _multi_env_provider((0, 1, 2)))
    try:
        visualizer.step(1 / 60)
        (camera,) = [m for m in stub.session.sent if m["type"] == "set_camera_view"]
        positions = [_pose_for(object_id)[0] for _spec, _canonical, object_id in _binding_table()]
        expected = [sum(position[axis] for position in positions) / len(positions) for axis in range(3)]
        assert camera["target"] == pytest.approx(expected)
    finally:
        visualizer.close()


def _camera_messages(stub: _BridgeStub) -> list[dict[str, Any]]:
    return [message for message in stub.session.sent if message["type"] == "set_camera_view"]


def _shift_poses(provider: FakeProvider, dx: float) -> None:
    for path, (position, quat_xyzw) in list(provider._poses.items()):
        provider._poses[path] = ((position[0] + dx, position[1], position[2]), quat_xyzw)


def test_camera_follow_is_off_by_default(monkeypatch, tmp_path):
    # The one-shot contract stays the default: a moving robot does not drag the camera.
    provider = _multi_env_provider((0,))
    visualizer, stub = _init_multi_env(monkeypatch, tmp_path, provider)
    try:
        assert visualizer.cfg.backend.camera_follow is False
        visualizer.step(1 / 60)
        _shift_poses(provider, 1.0)
        visualizer.step(1 / 60)
        assert len(_camera_messages(stub)) == 1
    finally:
        visualizer.close()


def test_camera_follow_tracks_the_first_env_with_a_deadband(monkeypatch, tmp_path):
    # PTC-14: the camera did not follow. With camera_follow on, every published frame whose
    # look-at moved past the deadband re-sends the view; a still robot sends nothing, and the
    # eye keeps the current view's offset from the target.
    provider = _multi_env_provider((0,))
    visualizer, stub = _init_multi_env(monkeypatch, tmp_path, provider, camera_follow=True)
    try:
        visualizer.step(1 / 60)
        (first,) = _camera_messages(stub)
        assert [e - t for e, t in zip(first["eye"], first["target"])] == pytest.approx(
            list(o3de_visualizer.AUTO_FRAME_EYE_OFFSET)
        )
        visualizer.step(1 / 60)  # nothing moved: no new message
        assert len(_camera_messages(stub)) == 1
        _shift_poses(provider, 0.001)  # inside the deadband
        visualizer.step(1 / 60)
        assert len(_camera_messages(stub)) == 1
        _shift_poses(provider, 1.0)
        visualizer.step(1 / 60)
        second = _camera_messages(stub)[-1]
        assert len(_camera_messages(stub)) == 2
        assert second["target"][0] == pytest.approx(first["target"][0] + 1.001)
        # An explicit view sets a new angle/distance; follow keeps that offset from now on.
        visualizer.set_camera_view(eye=(0.0, 0.0, 10.0), target=(0.0, 0.0, 0.0))
        _shift_poses(provider, 1.0)
        visualizer.step(1 / 60)
        third = _camera_messages(stub)[-1]
        assert [e - t for e, t in zip(third["eye"], third["target"])] == pytest.approx([0.0, 0.0, 10.0])
        assert third["target"][0] == pytest.approx(second["target"][0] + 1.0)
    finally:
        visualizer.close()


@pytest.mark.parametrize(("value", "expected"), [("1", True), ("TRUE", True), ("off", False), ("", False)])
def test_camera_follow_env_var_overrides_default(monkeypatch, value, expected):
    from isaaclab_o3de.visualizers import o3de_visualizer_cfg

    monkeypatch.setenv(o3de_visualizer_cfg.CAMERA_FOLLOW_ENV_VAR, value)
    assert O3DEBackendCfg().camera_follow is expected
    if value == "off":
        assert _visualizer_cfg(camera_follow=True).backend.camera_follow is False


def test_mesh_mapping_file_ships_mesh_visuals_and_requests_mapping_version_2(monkeypatch, tmp_path):
    # A scene mapping v2 file (assembled from the kit's Cartpole manifest) drives the same
    # pipeline: the handshake asks for mapping version 2, and load_scene carries the shared
    # mesh table plus per-link visuals instead of placeholder boxes.
    manifest = kit_manifest.load_manifest(Path(__file__).parent / "data" / "kit_v2.1" / "cartpole.json")
    document = kit_manifest.assemble_scene_mapping(
        "cartpole", robots=[kit_manifest.KitAsset("cartpole", manifest, "assets/usdrouteb/cartpole")]
    )
    mapping_file = tmp_path / "cartpole_mesh.json"
    mapping_file.write_text(json.dumps(document), encoding="utf-8")
    paths = tuple(f"/World/envs/env_0/Robot/{link}" for link in ("cart", "pole", "slider"))
    stub = _BridgeStub(StubSession())
    stub.install(monkeypatch)
    cfg = _visualizer_cfg(
        host="stub-host", port=7433, shm_path=str(tmp_path / "state.bin"), mapping_resource=str(mapping_file)
    )
    visualizer = O3DEVisualizer(cfg)
    _initialize(visualizer, FakeProvider(paths, {path: ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)) for path in paths}))
    try:
        assert stub.client.connect_mapping_version == robot_mapping.MESH_MAPPING_VERSION
        message = stub.session.sent[0]
        assert message["mapping_version"] == robot_mapping.MESH_MAPPING_VERSION
        assert [asset["mesh_asset_id"] for asset in message["mesh_assets"]] == ["cartpole/fde2d3292adf28e4"]
        assert [entry["name"] for entry in message["objects"]] == [
            "robot:cartpole:cart",
            "robot:cartpole:pole",
            "robot:cartpole:slider",
        ]
        assert all(len(entry["visuals"]) == 1 and "size" not in entry for entry in message["objects"])
        visualizer.step(1.0 / 60.0)
        assert visualizer.is_running()
    finally:
        visualizer.close()
