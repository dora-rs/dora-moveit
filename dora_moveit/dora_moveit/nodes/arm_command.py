"""The arm_command app: serves arm_api (docs/ARM_API.md) on two loopback UDP ports.

Run as ``python -m dora_moveit.nodes.arm_command``. Inputs: MoveGroup's (``arm_joint_state``, ``gate_status``,
the planner, IK and executor answers) plus ``tick`` (dora/timer/millis/50), on which the sockets are drained and
the active motions advance. Variables: ``ARM_API_OPERATOR_PORT`` (default 9988), ``ARM_API_APP_PORT`` (default
9989, ``off`` disables it), ``ARM_COMMAND_WORKSPACE``, ``ARM_COMMAND_MOTION_TIMEOUT_S`` and
``DORA_MOVEIT_END_EFFECTOR``, ``ARRIVAL_TOLERANCE`` (rad, default 0.02: the executor's, which the renderer writes
into the app's env). ``ARM_EXEC_CONFIG`` (a file, docs/ARM_API.md "Managed mode (arm-exec/2)") turns on managed mode:
the file is read and checked at start, before MoveGroup is connected, and a fault in it ends the start naming the key
(never the token). The sockets are bound only after MoveGroup has connected, so a request sent while the
dataflow starts gets no reply instead of running seconds later.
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
from dora_moveit.arm_exec import ARM_EXEC_CONFIG_ENV
from dora_moveit.arm_exec.config import ArmExecConfig, load_arm_exec_config
from dora_moveit.controller.state_input import require_description


def start(env: Mapping[str, str], node, make_group: Callable[[Any], Any],
          open_socket: Callable[[int], socket.socket] = make_socket
          ) -> Tuple[Any, ArmCommandState, Dict[str, Optional[socket.socket]]]:
    """Read the configuration, connect MoveGroup, then bind the sockets."""
    try:
        config = ArmCommandConfig.from_env(env)
    except ValueError as exc:
        raise SystemExit(f"arm_command: {exc}")
    exec_config: Optional[ArmExecConfig] = None
    if config.managed:
        resources = ["arm", "gripper"] if config.end_effector is not None else ["arm"]
        try:
            exec_config = load_arm_exec_config(Path(env[ARM_EXEC_CONFIG_ENV].strip()), config.operator_port,
                                               config.app_port, resources)
        except ValueError as exc:
            raise SystemExit(f"arm_command: {exc}")
    description = require_description("arm_command")
    group = make_group(node)  # blocks until MoveGroup is connected
    sockets: Dict[str, Optional[socket.socket]] = {"operator": None, "app": None}
    for name, port in (("operator", config.operator_port), ("app", config.app_port)):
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
    app = f"127.0.0.1:{config.app_port}" if config.app_port is not None else "off"
    managed = ", managed by arm-exec/2" if config.managed else ""
    print(f"arm_command: arm_api {API_VERSION}, operator port 127.0.0.1:{config.operator_port}, app port {app}"
          f"{managed}", flush=True)
    return group, state, sockets


def serve(events: Iterable[dict], group, state: ArmCommandState, sockets: Dict[str, Optional[socket.socket]],
          clock: Callable[[], float] = time.monotonic) -> None:
    """Feed every event to MoveGroup; on ``tick`` answer the waiting datagrams and advance the motions.

    ``clock`` is the only time source handed to the core, so receive times and request times are comparable.
    """
    for event in events:
        if event["type"] == "STOP":
            group.handle_event(event)
            return
        if event["type"] != "INPUT":
            continue
        note_input(state, event["id"], clock())
        group.handle_event(event)
        if event["id"] == "tick":
            now = clock()
            for kind, name in ((OPERATOR, "operator"), (APP, "app")):
                sock = sockets.get(name)
                if sock is not None:
                    drain(sock, kind, state, now)
            step(state, now)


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
