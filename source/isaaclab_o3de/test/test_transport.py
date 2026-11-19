# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless unit tests for the O3DE bridge TCP transport, handshake client, and state fallback channel.

The O3DE C++ listener lives in the ``IsaacLabBridge`` Gem and is out of scope here. These tests
drive the Python transport against :class:`StubO3DEServer`, a threaded in-process stand-in for
the O3DE listener that speaks the same newline-terminated JSON control protocol.
"""

from __future__ import annotations

import base64
import contextlib
import json
import socket
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest
from isaaclab_o3de.bridge import client, protocol, transport
from isaaclab_o3de.scene_import import robot_mapping

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


OMIT = object()
"""Handshake-override value that deletes the key from the stub's reply (e.g. a pre-protocol-3 bridge)."""


class StubO3DEServer:
    """Threaded stand-in for the O3DE control-channel listener.

    Binds an ephemeral localhost port and reads newline-terminated JSON control messages one line
    at a time. It answers per the handshake contract: ``handshake_request`` gets a
    ``handshake_response`` echoing the requested protocol version and advertising every mapping
    version, and every other message is echoed back verbatim. All received messages are
    recorded for assertions.

    Args:
        handshake_reply_overrides: Fields merged over the default handshake response, so tests can
            force a rejection, a version mismatch, or an unexpected reply type; a value of
            :data:`OMIT` deletes the field.
        close_after_handshake: Close the connection right after answering the handshake.
        raw_greeting: Raw bytes sent to the client immediately after accept, before reading anything.
        silent: Record messages but never reply (used to force handshake timeouts).
        line_ending: Line terminator appended to every reply the stub sends (default ``b"\\n"``).
            ``b"\\r\\n"`` mimics a C++ peer that writes CRLF-terminated text lines.
    """

    def __init__(
        self,
        *,
        handshake_reply_overrides: dict[str, Any] | None = None,
        close_after_handshake: bool = False,
        raw_greeting: bytes | None = None,
        silent: bool = False,
        line_ending: bytes = b"\n",
    ) -> None:
        self._handshake_reply_overrides = handshake_reply_overrides or {}
        self._close_after_handshake = close_after_handshake
        self._raw_greeting = raw_greeting
        self._silent = silent
        self._line_ending = line_ending
        self._received: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._connection_done = threading.Event()
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(1)
        self.port = self._listener.getsockname()[1]
        self._thread = threading.Thread(target=self._serve, daemon=True, name=f"stub-o3de-{self.port}")
        self._thread.start()

    def _serve(self) -> None:
        try:
            self._listener.settimeout(0.5)
            while not self._stop.is_set():
                try:
                    conn, _address = self._listener.accept()
                except TimeoutError:
                    continue
                with conn:
                    try:
                        self._handle_connection(conn)
                    finally:
                        self._connection_done.set()
        except OSError:
            pass  # the listener was closed by close(); the stub is shutting down

    def _handle_connection(self, conn: socket.socket) -> None:
        if self._raw_greeting is not None:
            conn.sendall(self._raw_greeting)
        conn.settimeout(0.2)
        buffer = b""
        while not self._stop.is_set():
            try:
                chunk = conn.recv(4096)
            except TimeoutError:
                continue
            except OSError:
                return  # the client reset the connection
            if not chunk:
                return  # clean EOF: the client closed its side
            buffer += chunk
            while b"\n" in buffer:
                raw_line, buffer = buffer.split(b"\n", 1)
                if not raw_line:
                    continue
                try:
                    message = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue  # a torn or garbage line must not kill the stub thread
                with self._lock:
                    self._received.append(message)
                if self._silent:
                    continue
                reply = self._reply_to(message)
                try:
                    conn.sendall(reply)
                except OSError:
                    return  # the client vanished mid-echo
                if self._close_after_handshake and message.get("type") == "handshake_request":
                    return

    def _reply_to(self, message: dict[str, Any]) -> bytes:
        if message.get("type") != "handshake_request":
            reply = protocol.encode_control(message)  # everything else is echoed back verbatim
        else:
            handshake = {
                "type": "handshake_response",
                "protocol_version": message.get("protocol_version", protocol.PROTOCOL_VERSION),
                "server": "o3de",
                "accepted": True,
                "mapping_versions": list(robot_mapping.SUPPORTED_MAPPING_VERSIONS),
            }
            for key, value in self._handshake_reply_overrides.items():
                if value is OMIT:
                    handshake.pop(key, None)
                else:
                    handshake[key] = value
            reply = protocol.encode_control(handshake)
        # Swap the trailing newline for the configured line ending so the stub can mimic peers
        # that terminate text lines with something other than a bare "\n".
        return reply[:-1] + self._line_ending

    def received_messages(self) -> list[dict[str, Any]]:
        """Return a snapshot of every control message the stub has read so far."""
        with self._lock:
            return list(self._received)

    def wait_for(self, predicate: Callable[[dict[str, Any]], bool], timeout_s: float) -> list[dict[str, Any]]:
        """Block until at least one recorded message matches ``predicate``, then return all matches.

        Returns an empty list if the timeout elapses first, so callers keep the assertion strict.
        """
        deadline = time.monotonic() + timeout_s
        while True:
            matches = [message for message in self.received_messages() if predicate(message)]
            if matches or time.monotonic() >= deadline:
                return matches
            time.sleep(0.01)

    def wait_for_disconnect(self, timeout_s: float) -> bool:
        """Return ``True`` once the accepted connection has ended, so recordings are final."""
        return self._connection_done.wait(timeout_s)

    def close(self) -> None:
        """Stop the stub: close the listener, unblock the serve thread, and join it."""
        self._stop.set()
        with contextlib.suppress(OSError):
            self._listener.close()
        self._thread.join(timeout=2.0)


def test_handshake_success_exposes_negotiated_session_fields():
    stub = StubO3DEServer()
    bridge = client.O3DEBridgeClient(port=stub.port)
    try:
        session = bridge.connect(timeout_s=5.0)
        assert session.protocol_version == protocol.PROTOCOL_VERSION
        assert session.server_name == "o3de"
        assert stub.received_messages()[0] == {
            "type": "handshake_request",
            "protocol_version": protocol.PROTOCOL_VERSION,
            "client": "isaaclab",
            "capabilities": ["visualizer"],
        }
    finally:
        bridge.close()
        stub.close()


def test_connect_to_dead_port_raises_connection_error():
    # Bind an ephemeral port and immediately drop it, guaranteeing nobody listens there.
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    dead_port = probe.getsockname()[1]
    probe.close()
    bridge = client.O3DEBridgeClient(port=dead_port)
    try:
        with pytest.raises(transport.O3DEConnectionError, match="Failed to connect"):
            bridge.connect(timeout_s=0.5)
    finally:
        bridge.close()


def test_handshake_rejection_raises_connection_error():
    stub = StubO3DEServer(handshake_reply_overrides={"accepted": False, "reason": "stub rejection"})
    bridge = client.O3DEBridgeClient(port=stub.port)
    try:
        with pytest.raises(transport.O3DEConnectionError, match="rejected"):
            bridge.connect(timeout_s=5.0)
    finally:
        bridge.close()
        stub.close()


def test_handshake_protocol_version_mismatch_raises():
    stub = StubO3DEServer(handshake_reply_overrides={"protocol_version": protocol.PROTOCOL_VERSION + 1})
    bridge = client.O3DEBridgeClient(port=stub.port)
    try:
        with pytest.raises(transport.O3DEConnectionError, match="protocol version mismatch"):
            bridge.connect(timeout_s=5.0)
    finally:
        bridge.close()
        stub.close()


def test_handshake_against_a_pre_protocol_3_bridge_fails_loudly():
    # The PTC-14 gem echoed any requested protocol_version, accepted everything, and never
    # advertised mapping versions: the echo check alone passes, so the missing list must fail
    # the connect — otherwise every state frame would be dropped silently by a mismatched gem.
    stub = StubO3DEServer(handshake_reply_overrides={"mapping_versions": OMIT})
    bridge = client.O3DEBridgeClient(port=stub.port)
    try:
        with pytest.raises(transport.O3DEConnectionError, match="predates protocol 3"):
            bridge.connect(timeout_s=5.0, mapping_version=robot_mapping.MAPPING_VERSION)
    finally:
        bridge.close()
        stub.close()


def test_handshake_rejects_a_mapping_version_the_server_cannot_spawn():
    stub = StubO3DEServer(handshake_reply_overrides={"mapping_versions": [robot_mapping.MAPPING_VERSION]})
    bridge = client.O3DEBridgeClient(port=stub.port)
    try:
        with pytest.raises(transport.O3DEConnectionError, match="cannot spawn scene mapping version 2"):
            bridge.connect(timeout_s=5.0, mapping_version=robot_mapping.MESH_MAPPING_VERSION)
    finally:
        bridge.close()
        stub.close()


def test_server_side_version_rejection_surfaces_its_reason():
    # A protocol-3 gem answers a mismatched request with accepted=false and its own version.
    stub = StubO3DEServer(
        handshake_reply_overrides={
            "accepted": False,
            "protocol_version": protocol.PROTOCOL_VERSION + 1,
            "reason": "protocol_version 3 requested; this bridge implements 4",
        }
    )
    bridge = client.O3DEBridgeClient(port=stub.port)
    try:
        with pytest.raises(transport.O3DEConnectionError, match="this bridge implements 4"):
            bridge.connect(timeout_s=5.0, mapping_version=robot_mapping.MAPPING_VERSION)
    finally:
        bridge.close()
        stub.close()


def test_handshake_sends_the_mapping_version_and_exposes_the_servers_list():
    stub = StubO3DEServer()
    bridge = client.O3DEBridgeClient(port=stub.port)
    try:
        session = bridge.connect(timeout_s=5.0, mapping_version=robot_mapping.MESH_MAPPING_VERSION)
        assert session.mapping_versions == robot_mapping.SUPPORTED_MAPPING_VERSIONS
        request = stub.wait_for(lambda message: message.get("type") == "handshake_request", timeout_s=5.0)[0]
        assert request["protocol_version"] == protocol.PROTOCOL_VERSION == 3
        assert request["mapping_version"] == robot_mapping.MESH_MAPPING_VERSION
    finally:
        bridge.close()
        stub.close()


def test_heartbeat_thread_sends_heartbeats():
    stub = StubO3DEServer()
    bridge = client.O3DEBridgeClient(port=stub.port)
    try:
        session = bridge.connect(timeout_s=5.0)
        time.sleep(2.5)  # at least one 2 s heartbeat tick, plus scheduling slack
        heartbeats = stub.wait_for(lambda message: message.get("type") == "heartbeat", timeout_s=5.0)
        assert len(heartbeats) >= 1
        assert session.heartbeat_alive is True
    finally:
        bridge.close()
        stub.close()


def test_close_is_idempotent_and_sends_exactly_one_shutdown():
    stub = StubO3DEServer()
    bridge = client.O3DEBridgeClient(port=stub.port)
    try:
        session = bridge.connect(timeout_s=5.0)
        session.close()
        session.close()  # the second session-level close must be a no-op
        bridge.close()  # the client-level close must not re-send the shutdown either
        bridge.close()
        assert stub.wait_for_disconnect(timeout_s=5.0)
        shutdowns = [message for message in stub.received_messages() if message.get("type") == "shutdown"]
        assert len(shutdowns) == 1
        # close() must have actually terminated the heartbeat thread, not just flagged it.
        assert session._heartbeat_thread is not None
        assert session._heartbeat_thread.is_alive() is False
    finally:
        bridge.close()
        stub.close()


def test_fallback_state_channel_ships_frame_bytes_over_control_channel():
    stub = StubO3DEServer()
    bridge = client.O3DEBridgeClient(port=stub.port)
    try:
        session = bridge.connect(timeout_s=5.0)
        frame = protocol.SceneStateFrame(
            sequence=7,
            sim_time=1.25,
            objects=[
                protocol.ObjectState(
                    object_id=3,
                    position=(1.0, 2.0, 3.0),
                    quat_xyzw=(0.0, 0.0, 0.0, 1.0),
                    flags=protocol.FLAG_VISIBLE,
                )
            ],
        )
        fallback = transport.FallbackStateChannel(session.control_channel)
        fallback.write(frame)
        sent = stub.wait_for(lambda message: message.get("type") == "state_frame", timeout_s=5.0)
        assert len(sent) == 1
        assert base64.b64decode(sent[0]["data_b64"]) == frame.encode()
    finally:
        bridge.close()
        stub.close()


def test_recv_timeout_raises_connection_error():
    stub = StubO3DEServer()
    channel = transport.ControlChannel(port=stub.port)
    try:
        channel.connect(timeout_s=5.0)
        with pytest.raises(transport.O3DEConnectionError, match="Timed out"):
            channel.recv(timeout_s=0.2)
    finally:
        channel.close()
        stub.close()


def test_zero_budget_recv_is_a_non_blocking_poll():
    # The visualizer polls once per step with a zero budget: a quiet channel must report the
    # routine timeout without sleeping (a 1 ms budget slept ~15.6 ms per step on Windows).
    stub = StubO3DEServer()
    channel = transport.ControlChannel(port=stub.port)
    try:
        channel.connect(timeout_s=5.0)
        start = time.perf_counter()
        for _ in range(20):
            with pytest.raises(transport.O3DEConnectionError, match="^Timed out after"):
                channel.recv(timeout_s=0.0)
        assert (time.perf_counter() - start) / 20 < 0.005
    finally:
        channel.close()
        stub.close()


def test_zero_budget_recv_returns_a_message_that_already_arrived():
    stub = StubO3DEServer()
    channel = transport.ControlChannel(port=stub.port)
    try:
        channel.connect(timeout_s=5.0)
        channel.send({"type": "ping", "nonce": 7})
        assert stub.wait_for(lambda message: message.get("type") == "ping", timeout_s=5.0)
        deadline = time.monotonic() + 5.0
        while True:  # the echo is in flight on loopback; poll as the visualizer would
            try:
                assert channel.recv(timeout_s=0.0) == {"type": "ping", "nonce": 7}
                break
            except transport.O3DEConnectionError:
                assert time.monotonic() < deadline, "the echoed message never became readable"
                time.sleep(0.01)
    finally:
        channel.close()
        stub.close()


def test_recv_on_a_socket_closed_underneath_raises_connection_error():
    # The heartbeat thread may close the socket while the main thread polls; select() on the
    # dead socket must surface as the transport's error type, not a bare ValueError.
    stub = StubO3DEServer()
    channel = transport.ControlChannel(port=stub.port)
    try:
        channel.connect(timeout_s=5.0)
        channel._sock.close()  # noqa: SLF001 - simulate a concurrent close of the live socket
        with pytest.raises(transport.O3DEConnectionError, match="receive .* failed"):
            channel.recv(timeout_s=0.0)
    finally:
        channel.close()
        stub.close()


def test_session_send_and_recv_round_trip_through_stub_echo():
    stub = StubO3DEServer()
    bridge = client.O3DEBridgeClient(port=stub.port)
    try:
        session = bridge.connect(timeout_s=5.0)
        session.send_control({"type": "ping", "nonce": 42})
        assert session.recv_control(timeout_s=5.0) == {"type": "ping", "nonce": 42}
    finally:
        bridge.close()
        stub.close()


def test_recv_raises_when_peer_closes_connection():
    stub = StubO3DEServer(close_after_handshake=True)
    bridge = client.O3DEBridgeClient(port=stub.port)
    try:
        session = bridge.connect(timeout_s=5.0)
        with pytest.raises(transport.O3DEConnectionError, match="closed the control connection"):
            session.recv_control(timeout_s=5.0)
    finally:
        bridge.close()
        stub.close()


def test_handshake_timeout_raises_connection_error():
    stub = StubO3DEServer(silent=True)
    bridge = client.O3DEBridgeClient(port=stub.port)
    try:
        with pytest.raises(transport.O3DEConnectionError, match="Timed out"):
            bridge.connect(timeout_s=0.3)
    finally:
        bridge.close()
        stub.close()


def test_handshake_rejects_unexpected_reply_type():
    stub = StubO3DEServer(handshake_reply_overrides={"type": "error", "message": "stub is unhappy"})
    bridge = client.O3DEBridgeClient(port=stub.port)
    try:
        with pytest.raises(transport.O3DEConnectionError, match="instead of 'handshake_response'"):
            bridge.connect(timeout_s=5.0)
    finally:
        bridge.close()
        stub.close()


def test_heartbeat_send_failure_is_recorded_silently():
    stub = StubO3DEServer(close_after_handshake=True)
    bridge = client.O3DEBridgeClient(port=stub.port)
    try:
        session = bridge.connect(timeout_s=5.0)
        # The first send may slip through a half-closed socket, so a fixed sleep is flaky on slow
        # machines. Poll `heartbeat_alive` at 50 ms intervals with a deadline generous enough for
        # several 2 s heartbeat ticks, mirroring the stub's `wait_for` deadline pattern; the test
        # only fails once the deadline itself is reached.
        deadline = time.monotonic() + 10.0
        while session.heartbeat_alive and time.monotonic() < deadline:
            time.sleep(0.05)
        assert session.heartbeat_alive is False
        # The failure must also be identifiable post mortem: `heartbeat_error` carries the
        # exception text of the failed send, which is never raised into this thread.
        assert session.heartbeat_error is not None
        assert "Control-channel send" in session.heartbeat_error
    finally:
        bridge.close()  # must not raise despite the dead channel
        stub.close()


def test_recv_raises_on_malformed_control_line():
    stub = StubO3DEServer(raw_greeting=b"this is not json\n")
    bridge = client.O3DEBridgeClient(port=stub.port)
    try:
        with pytest.raises(transport.O3DEConnectionError, match="malformed control message"):
            bridge.connect(timeout_s=5.0)
    finally:
        bridge.close()
        stub.close()


def test_closed_control_channel_is_inert():
    channel = transport.ControlChannel(port=1)
    channel.close()
    channel.close()  # closing twice must stay a no-op
    with pytest.raises(transport.O3DEConnectionError, match="not connected"):
        channel.send({"type": "heartbeat"})
    with pytest.raises(transport.O3DEConnectionError, match="not connected"):
        channel.recv(timeout_s=0.1)


def test_connect_twice_on_same_channel_raises():
    stub = StubO3DEServer()
    channel = transport.ControlChannel(port=stub.port)
    try:
        channel.connect(timeout_s=5.0)
        with pytest.raises(transport.O3DEConnectionError, match="already connected"):
            channel.connect(timeout_s=5.0)
    finally:
        channel.close()
        stub.close()


def test_handshake_survives_crlf_line_endings():
    # A C++ peer may terminate its text lines with CRLF: the framer must split on the "\n" and the
    # decoder must tolerate the trailing "\r" left on the line.
    stub = StubO3DEServer(line_ending=b"\r\n")
    bridge = client.O3DEBridgeClient(port=stub.port)
    try:
        session = bridge.connect(timeout_s=5.0)
        assert session.server_name == "o3de"
    finally:
        bridge.close()
        stub.close()


def test_framer_keeps_second_message_from_a_batched_send():
    # One stub write carries two lines: the handshake response plus a follow-up message. The
    # handshake must consume the first line only, and the second must still be receivable.
    handshake = {
        "type": "handshake_response",
        "protocol_version": protocol.PROTOCOL_VERSION,
        "server": "o3de",
        "accepted": True,
        "mapping_versions": [1, 2],
    }
    follow_up = {"type": "ping", "nonce": 7}
    stub = StubO3DEServer(raw_greeting=protocol.encode_control(handshake) + protocol.encode_control(follow_up))
    bridge = client.O3DEBridgeClient(port=stub.port)
    try:
        session = bridge.connect(timeout_s=5.0)
        assert session.server_name == "o3de"
        assert session.recv_control(timeout_s=5.0) == follow_up
    finally:
        bridge.close()
        stub.close()


def test_recv_survives_a_torn_line_across_a_timeout():
    # A peer may flush one response line in two writes. The client's short recv must time out on
    # the half line without discarding the buffered bytes, and the completed line must decode.
    handshake = {
        "type": "handshake_response",
        "protocol_version": protocol.PROTOCOL_VERSION,
        "server": "o3de",
        "accepted": True,
    }
    wire = protocol.encode_control(handshake)
    midpoint = len(wire) // 2
    first_half_sent = threading.Event()

    def tear_then_complete(listener: socket.socket) -> None:
        try:
            conn, _address = listener.accept()
        except OSError:
            return  # the listener was closed before the client ever connected
        with conn:
            conn.recv(4096)  # consume the handshake request before answering with the torn line
            conn.sendall(wire[:midpoint])
            first_half_sent.set()  # the bytes are queued in the client's kernel receive buffer
            time.sleep(0.3)  # outlast the short recv below, so the line really arrives torn
            conn.sendall(wire[midpoint:])

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    serve_thread = threading.Thread(target=tear_then_complete, args=(listener,), daemon=True, name="torn-line-stub")
    serve_thread.start()
    channel = transport.ControlChannel(port=listener.getsockname()[1])
    try:
        channel.connect(timeout_s=5.0)
        channel.send({"type": "handshake_request", "protocol_version": protocol.PROTOCOL_VERSION})
        assert first_half_sent.wait(timeout=5.0)
        with pytest.raises(transport.O3DEConnectionError, match="Timed out"):
            channel.recv(timeout_s=0.1)
        assert channel.recv(timeout_s=5.0) == handshake
    finally:
        channel.close()
        listener.close()


def test_framer_skips_blank_lines_before_the_first_message():
    # Pins the blank-line skip: a peer that emits stray CRLF blank lines before its first real
    # message must not wedge (or fail) the handshake with a malformed-line error.
    stub = StubO3DEServer(raw_greeting=b"\r\n\r\n")
    bridge = client.O3DEBridgeClient(port=stub.port)
    try:
        session = bridge.connect(timeout_s=5.0)
        assert session.server_name == "o3de"
    finally:
        bridge.close()
        stub.close()
