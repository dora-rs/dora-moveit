"""The arm_command app: serves arm_api (docs/ARM_API.md) on two loopback UDP ports, and arm-exec/2 (docs/ARM_EXEC.md)
on a third one in managed mode.

Run as ``python -m dora_moveit.nodes.arm_command``. Inputs: MoveGroup's (``arm_joint_state``, ``gate_status``,
the planner, IK and executor answers) plus ``arm_status`` and ``tick`` (dora/timer/millis/50), on which the sockets
are drained and the active motions advance. Variables: ``ARM_API_OPERATOR_PORT`` (default 9988),
``ARM_API_APP_PORT`` (default 9989, ``off`` disables it), ``ARM_COMMAND_WORKSPACE``,
``ARM_COMMAND_MOTION_TIMEOUT_S`` and ``DORA_MOVEIT_END_EFFECTOR``, ``ARRIVAL_TOLERANCE`` (rad, default 0.02: the
executor's, which the renderer writes into the app's env). ``ARM_EXEC_CONFIG`` (a file, docs/ARM_API.md "Managed mode
(arm-exec/2)") turns on managed mode: the file is read and checked at start, before MoveGroup is connected, and a
fault in it ends the start naming the key (never the token); so does a host without a boot id. The sockets are bound
only after MoveGroup has connected, so a request sent while the dataflow starts gets no reply instead of running
seconds later.

Managed mode, on every event: ``arm_joint_state`` and ``arm_status`` also go to the arm-exec/2 server
(``ArmExecServer.on_input``); on ``tick`` the operator port is drained as before, then at most 32 arm-exec/2
datagrams (each handled at the clock read right after it was received, the reply sent to its sender), then the
server's ``step`` runs *in place of* arm_api's (it runs arm_api's step itself; never both). The server is built in
``start``, right after the ``ArmCommandState`` and before any request, and every ``now_ns`` comes from its clock
(``time.monotonic_ns``, the same clock that stamps its fence acks).
"""

import os
import socket
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Tuple

from dora_moveit.arm_api import API_VERSION
from dora_moveit.arm_api.server import ArmCommandConfig, ArmCommandState, note_input, step
from dora_moveit.arm_api.udp import drain, make_socket
from dora_moveit.arm_api.wire import APP, OPERATOR
from dora_moveit.arm_exec import ARM_EXEC_CONFIG_ENV, MAX_DATAGRAM, MAX_PER_TICK
from dora_moveit.arm_exec.config import ArmExecConfig, load_arm_exec_config
from dora_moveit.arm_exec.samples import JOINT_SOURCE_ID, STATUS_SOURCE_ID
from dora_moveit.arm_exec.server import ArmExecServer
from dora_moveit.controller.source_stamps import host_boot_id
from dora_moveit.controller.state_input import require_description

EXEC_INPUTS = (JOINT_SOURCE_ID, STATUS_SOURCE_ID)  # the stamped streams the arm-exec/2 server reads


def start(env: Mapping[str, str], node, make_group: Callable[[Any], Any],
          open_socket: Callable[[int], socket.socket] = make_socket,
          clock_ns: Callable[[], int] = time.monotonic_ns
          ) -> Tuple[Any, ArmCommandState, Dict[str, Optional[socket.socket]]]:
    """Read the configuration, connect MoveGroup, then bind the sockets (``operator``, ``app``, ``exec``; None when
    off). In managed mode the arm-exec/2 server is built here, as ``state.exec_server``, with ``clock_ns``."""
    try:
        config = ArmCommandConfig.from_env(env)
    except ValueError as exc:
        raise SystemExit(f"arm_command: {exc}")
    exec_config: Optional[ArmExecConfig] = None
    boot_id: Optional[str] = None
    if config.managed:
        resources = ["arm", "gripper"] if config.end_effector is not None else ["arm"]
        try:
            exec_config = load_arm_exec_config(Path(env[ARM_EXEC_CONFIG_ENV].strip()), config.operator_port,
                                               config.app_port, resources)
        except ValueError as exc:
            raise SystemExit(f"arm_command: {exc}")
        try:
            boot_id = host_boot_id()
        except RuntimeError as exc:
            raise SystemExit(f"arm_command: managed mode (arm-exec/2) needs the host boot id: {exc}")
    description = require_description("arm_command")
    group = make_group(node)  # blocks until MoveGroup is connected
    sockets: Dict[str, Optional[socket.socket]] = {"operator": None, "app": None, "exec": None}
    exec_port = exec_config.port if exec_config is not None else None
    for name, port in (("operator", config.operator_port), ("app", config.app_port), ("exec", exec_port)):
        if port is None:
            continue
        try:
            sockets[name] = open_socket(port)
        except OSError as exc:
            for opened in sockets.values():
                if opened is not None:
                    opened.close()
            raise SystemExit(f"arm_command: cannot bind 127.0.0.1:{port}: {exc}")
    state = ArmCommandState(config, group, description)
    state.exec_config = exec_config
    if exec_config is not None:
        state.exec_server = ArmExecServer(exec_config, state, boot_id, clock_ns=clock_ns)
    app = f"127.0.0.1:{config.app_port}" if config.app_port is not None else "off"
    managed = f", managed by arm-exec/2 on 127.0.0.1:{exec_port}" if exec_config is not None else ""
    print(f"arm_command: arm_api {API_VERSION}, operator port 127.0.0.1:{config.operator_port}, app port {app}"
          f"{managed}", flush=True)
    return group, state, sockets


def drain_exec(sock: socket.socket, server: ArmExecServer, clock: Callable[[], float], clock_ns: Callable[[], int],
               max_datagrams: int = MAX_PER_TICK) -> int:
    """Answer at most ``max_datagrams`` arm-exec/2 datagrams waiting on ``sock``; returns how many were read.

    Each request is handled at ``clock()`` / ``clock_ns()`` read right after it was received (never before it was
    sent, so a health pulse or a lease issued just before the drain is not in the server's future). The reply goes
    to the sender; no reply when the server gives none (a driver call raised: the outcome is unknown); errors
    sending a reply are ignored. Nothing of a request is printed (it carries the token).
    """
    count = 0
    while count < max_datagrams:
        try:
            data, sender = sock.recvfrom(MAX_DATAGRAM + 1)  # a longer one is cut, and the server refuses it
        except BlockingIOError:
            break
        except OSError:  # e.g. ConnectionRefusedError from an ICMP error on an earlier reply: keep draining
            count += 1
            continue
        count += 1
        reply = server.handle(data, clock(), clock_ns())
        if reply is None:
            continue
        try:
            sock.sendto(reply, sender)
        except OSError:
            pass
    return count


def serve(events: Iterable[dict], group, state: ArmCommandState, sockets: Dict[str, Optional[socket.socket]],
          clock: Callable[[], float] = time.monotonic) -> None:
    """Feed every event to MoveGroup (and, in managed mode, the arm streams to the arm-exec/2 server); on ``tick``
    answer the waiting datagrams and advance the motions.

    ``clock`` is the only time source handed to the arm_api core, so receive times and request times are comparable;
    ``now_ns`` is always read from the arm-exec/2 server's ``clock_ns``.
    """
    server: Optional[ArmExecServer] = state.exec_server
    for event in events:
        if event["type"] == "STOP":
            group.handle_event(event)
            return
        if event["type"] != "INPUT":
            continue
        note_input(state, event["id"], clock())
        group.handle_event(event)
        if server is not None and event["id"] in EXEC_INPUTS:
            server.on_input(event["id"], event["value"], server.clock_ns())
        if event["id"] == "tick":
            now = clock()
            for kind, name in ((OPERATOR, "operator"), (APP, "app")):
                sock = sockets.get(name)
                if sock is not None:
                    drain(sock, kind, state, now)
            if server is None:
                step(state, now)
                continue
            exec_sock = sockets.get("exec")
            if exec_sock is not None:
                drain_exec(exec_sock, server, clock, server.clock_ns)
            server.step(clock(), server.clock_ns())  # in place of arm_api's step, which it runs


def main() -> None:
    from dora import Node

    from dora_moveit.workflow.move_group import MoveGroup

    node = Node()
    group, state, sockets = start(os.environ, node, lambda n: MoveGroup("arm", node=n))
    try:
        serve(node, group, state, sockets)
    finally:
        for sock in sockets.values():
            if sock is not None:
                sock.close()


if __name__ == "__main__":
    main()
