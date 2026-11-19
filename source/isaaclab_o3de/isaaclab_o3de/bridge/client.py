# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Handshake client for the O3DE bridge control channel.

:meth:`O3DEBridgeClient.connect` opens a :class:`~isaaclab_o3de.bridge.transport.ControlChannel`,
sends a ``handshake_request``, waits for the matching ``handshake_response``, and returns a live
:class:`O3DESession` once the peer accepts the protocol version the Python side implements. A
daemon heartbeat thread keeps the session warm and detects a dead peer without ever raising into
the main thread.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from typing import Any

from isaaclab_o3de.bridge import protocol, transport

logger = logging.getLogger(__name__)

HEARTBEAT_INTERVAL_S = 2.0
"""Delay between heartbeat messages while a session is connected."""


class O3DESession:
    """A connected, handshaked control channel to the O3DE bridge.

    The session owns the heartbeat thread started by :class:`O3DEBridgeClient` after a
    successful handshake. :meth:`send_control`/:meth:`recv_control` are thin pass-throughs to the
    channel; the channel's internal send lock keeps the heartbeat and the main thread from
    interleaving writes.

    :meth:`close` is idempotent: the first call stops the heartbeat, sends one
    ``{"type": "shutdown"}`` message, and closes the channel; later calls are no-ops.
    """

    def __init__(
        self,
        channel: transport.ControlChannel,
        *,
        protocol_version: int,
        server_name: str,
        mapping_versions: tuple[int, ...] = (),
    ) -> None:
        self._channel = channel
        self.protocol_version = protocol_version
        """Protocol version negotiated during the handshake."""
        self.server_name = server_name
        """Name the O3DE side reported during the handshake."""
        self.mapping_versions = mapping_versions
        """Scene-mapping schema versions the O3DE side can spawn, as it advertised them."""
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self._heartbeat_alive = True
        self._heartbeat_error: str | None = None
        self._closed = False

    @property
    def control_channel(self) -> transport.ControlChannel:
        """The underlying channel, e.g. for attaching a state-channel fallback."""
        return self._channel

    @property
    def heartbeat_alive(self) -> bool:
        """Whether the heartbeat thread is still sending successfully."""
        return self._heartbeat_alive

    @property
    def heartbeat_error(self) -> str | None:
        """Text of the last heartbeat failure, or ``None`` while every heartbeat has sent cleanly."""
        return self._heartbeat_error

    def send_control(self, message: dict[str, Any]) -> None:
        """Send one control message over the session's channel.

        Args:
            message: The control message payload.

        Raises:
            O3DEConnectionError: If the channel fails while sending.
        """
        self._channel.send(message)

    def recv_control(self, timeout_s: float) -> dict[str, Any]:
        """Receive one control message over the session's channel.

        Args:
            timeout_s: How long to wait for a complete message, in seconds.

        Returns:
            The decoded control message.

        Raises:
            O3DEConnectionError: If the wait times out or the peer disconnects.
        """
        return self._channel.recv(timeout_s)

    def _start_heartbeat(self, interval_s: float = HEARTBEAT_INTERVAL_S) -> None:
        """Start the daemon heartbeat thread; called by :class:`O3DEBridgeClient` after the handshake."""
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, args=(interval_s,), daemon=True, name="o3de-bridge-heartbeat"
        )
        self._heartbeat_thread.start()

    def _heartbeat_loop(self, interval_s: float) -> None:
        while not self._heartbeat_stop.wait(interval_s):
            try:
                self.send_control({"type": "heartbeat"})
            except transport.O3DEConnectionError as error:
                # A dead socket must never take the main thread down with it: record the failure
                # and keep looping, so the state stays observable via `heartbeat_alive` and
                # `heartbeat_error`. The debug log is the only trace of *why* the heart stopped.
                self._heartbeat_alive = False
                self._heartbeat_error = str(error)
                logger.debug("O3DE heartbeat failed: %s", error)

    def close(self) -> None:
        """Shut the session down. Idempotent, and never raises.

        Only the first call acts: it stops the heartbeat and — unless the heartbeat already
        failed — sends one ``{"type": "shutdown"}`` message before closing the channel. When the
        heartbeat already reported the peer dead, the shutdown send is skipped: it could not be
        delivered and would only add another send-lock wait.
        """
        if self._closed:
            return
        self._closed = True
        self._heartbeat_stop.set()
        if self._heartbeat_thread is not None:
            # The worst case is bounded, not a deadlock: a heartbeat stuck in sendall holds the
            # channel's send lock for up to SEND_TIMEOUT_S (10 s). This join gives up after
            # 2 * HEARTBEAT_INTERVAL_S (4 s), and the shutdown send below can then wait on the
            # same lock for up to another 10 s — roughly 14 s before close() returns regardless.
            self._heartbeat_thread.join(timeout=2 * HEARTBEAT_INTERVAL_S)
        if self._heartbeat_alive:
            # Best effort: the peer may already be gone; close the channel regardless.
            with contextlib.suppress(transport.O3DEConnectionError):
                self._channel.send({"type": "shutdown"})
        self._channel.close()


class O3DEBridgeClient:
    """Client that connects to the O3DE bridge and hands back live sessions.

    Args:
        host: Host the O3DE bridge listens on.
        port: Port the O3DE bridge listens on.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = transport.DEFAULT_CONTROL_PORT) -> None:
        self._host = host
        self._port = port
        self._session: O3DESession | None = None

    def connect(self, timeout_s: float = 5.0, mapping_version: int | None = None) -> O3DESession:
        """Connect to the O3DE bridge and perform the handshake.

        Args:
            timeout_s: Timeout for the TCP connect and for waiting on the handshake response.
            mapping_version: Schema version of the mapping the caller will load; the server must
                advertise it. ``None`` skips that check (control-channel-only sessions).

        Returns:
            The live session, with the heartbeat thread already running.

        Raises:
            O3DEConnectionError: If the connection fails, the handshake response times out, the
                server rejects the handshake, the negotiated protocol version does not match,
                the server predates the ``mapping_versions`` advertisement (protocol 3), or it
                cannot spawn ``mapping_version``. Every version mismatch fails here, before any
                ``load_scene`` or state frame is sent.

        Note:
            Calling :meth:`connect` again while a previous session is still open leaks that
            session's heartbeat thread and socket: the old heartbeat keeps sending on the old
            channel, and nothing ever stops it or closes it. Call :meth:`close` first — a failed
            connect cleans up after itself, but a successful one must be closed by the caller.
        """
        channel = transport.ControlChannel(self._host, self._port)
        channel.connect(timeout_s)
        request: dict[str, Any] = {
            "type": "handshake_request",
            "protocol_version": protocol.PROTOCOL_VERSION,
            "client": "isaaclab",
            "capabilities": ["visualizer"],
        }
        if mapping_version is not None:
            request["mapping_version"] = mapping_version
        try:
            channel.send(request)
            response = channel.recv(timeout_s)
        except transport.O3DEConnectionError:
            channel.close()
            raise
        error = self._handshake_error(response, mapping_version)
        if error is not None:
            channel.close()
            raise error
        session = O3DESession(
            channel,
            protocol_version=response["protocol_version"],
            server_name=response.get("server", "unknown"),
            mapping_versions=tuple(response["mapping_versions"]),
        )
        session._start_heartbeat(HEARTBEAT_INTERVAL_S)
        self._session = session
        return session

    @staticmethod
    def _handshake_error(
        response: dict[str, Any], mapping_version: int | None = None
    ) -> transport.O3DEConnectionError | None:
        """Validate a handshake response and describe the violation, if any."""
        if response.get("type") != "handshake_response":
            return transport.O3DEConnectionError(
                f"O3DE replied with {response.get('type')!r} instead of 'handshake_response' during the handshake."
            )
        if response.get("accepted") is not True:
            reason = response.get("reason", "no reason provided")
            return transport.O3DEConnectionError(f"O3DE server rejected the handshake (reason: {reason}).")
        if response.get("protocol_version") != protocol.PROTOCOL_VERSION:
            server_version = response.get("protocol_version")
            return transport.O3DEConnectionError(
                f"O3DE protocol version mismatch: server={server_version}, client={protocol.PROTOCOL_VERSION}."
            )
        mapping_versions = response.get("mapping_versions")
        if not isinstance(mapping_versions, list) or not all(
            isinstance(version, int) and not isinstance(version, bool) for version in mapping_versions
        ):
            # A pre-protocol-3 bridge echoes whatever version it is asked for and accepts every
            # handshake, so the echo above cannot catch it; it never sends this list.
            return transport.O3DEConnectionError(
                "O3DE handshake_response carries no 'mapping_versions' list: the IsaacLabBridge gem predates"
                f" protocol {protocol.PROTOCOL_VERSION} (it accepts any version and would drop every state frame)."
                " Rebuild the gem from the matching branch."
            )
        if mapping_version is not None and mapping_version not in mapping_versions:
            return transport.O3DEConnectionError(
                f"O3DE cannot spawn scene mapping version {mapping_version} (server supports {mapping_versions});"
                " rebuild the IsaacLabBridge gem or use a mapping of a supported version."
            )
        return None

    def close(self) -> None:
        """Close the most recent session. Idempotent, and a no-op if never connected."""
        if self._session is not None:
            self._session.close()
