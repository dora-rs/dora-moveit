"""The arm_command node in managed mode (arm-exec/2): start refusals, the socket bound after MoveGroup, the server
built before any request, the serve loop with fake sockets (at most 32 requests per tick, replies to the sender),
``server.step`` in place of arm_api's step, the arm streams fed to the server, and one monotonic clock.

Synthetic values only: the TTLs and the token below are test values, not recommendations.
"""

import inspect
import json
import socket
import time

import pytest

from dora_moveit.arm_api import HISTORY_SIZE
from dora_moveit.arm_api.udp import make_socket
from dora_moveit.arm_exec import SCHEMA_PATH
from dora_moveit.arm_exec import server as server_module
from dora_moveit.arm_exec.codec import load_schema, parse_strict
from dora_moveit.arm_exec.server import GENERIC_REPLY, ArmExecServer
from dora_moveit.controller.messages import (ArmStatus, ChainState, EndEffectorState, JointState, SourceStamp,
                                             encode)
from dora_moveit.nodes import arm_command
from dora_moveit.nodes.arm_command import drain_exec, serve, start

from ..arm_api.conftest import FakeDriver

SCHEMA = load_schema(SCHEMA_PATH)
BOOT = "boot-test-0001"
TOKEN = "synthetic-token-not-a-secret-4567"
OPERATOR_PORT, EXEC_PORT = 40001, 40003
NAMES = ("j1", "j2", "j3", "j4")
HOME = (0.3, -0.4, 0.6, 0.0)


class FakeSocket:
    """A non-blocking UDP socket: ``inbox`` holds ``(data, sender)`` (or an exception to raise), ``sent`` gets
    ``(data, addr)`` of every ``sendto``."""

    def __init__(self, port=0):
        self.port = port
        self.inbox = []
        self.sent = []
        self.closed = False
        self.send_error = None

    def recvfrom(self, size):
        if not self.inbox:
            raise BlockingIOError
        item = self.inbox.pop(0)
        if isinstance(item, BaseException):
            raise item
        data, sender = item
        return data[:size], sender

    def sendto(self, data, addr):
        if self.send_error is not None:
            raise self.send_error
        self.sent.append((bytes(data), addr))
        return len(data)

    def getsockname(self):
        return ("127.0.0.1", self.port)

    def close(self):
        self.closed = True


class Opener:
    """``open_socket`` for ``start``: a FakeSocket per port, the order of binds kept in ``log``."""

    def __init__(self, log=None, fail_port=None):
        self.log = log if log is not None else []
        self.sockets = {}
        self.fail_port = fail_port

    def __call__(self, port):
        self.log.append(("bind", port))
        if port == self.fail_port:
            raise OSError("address already in use (scripted)")
        sock = FakeSocket(port)
        self.sockets[port] = sock
        return sock


def _exec_file(tmp_path, **changes):
    data = {"protocol": "arm-exec/2", "port": EXEC_PORT, "token": TOKEN, "robot_id": "robot_1",
            "resources": ["arm"], "simulated": True, "max_pending": 8, "max_motions": 40,
            "health_max_ttl_ns": "7000000", "lease_max_ttl_ns": "9000000"}
    data.update(changes)
    p = tmp_path / "exec.json"
    p.write_text(json.dumps(data))
    return str(p)


def _managed_env(tmp_path, **changes):
    return {"ARM_API_OPERATOR_PORT": str(OPERATOR_PORT), "ARM_API_APP_PORT": "off",
            "ARM_EXEC_CONFIG": _exec_file(tmp_path, **changes)}


@pytest.fixture
def boot_id(monkeypatch):
    monkeypatch.setattr(arm_command, "host_boot_id", lambda: BOOT)
    return BOOT


class Clock:
    """The node's two clocks, far from time.monotonic(): ``now`` (s) and ``now_ns``; each read of ``ns`` advances it
    by ``step_ns`` so that reads are told apart."""

    def __init__(self, t=7000.0, step_ns=0):
        self.t = t
        self.step_ns = step_ns
        self.ns_value = int(t * 1e9)
        self.ns_reads = []

    def now(self):
        return self.t

    def ns(self):
        self.ns_value += self.step_ns
        self.ns_reads.append(self.ns_value)
        return self.ns_value


def _managed(tmp_path, clock=None, log=None, **changes):
    """start() in managed mode on fakes: (group, state, sockets, opener, driver)."""
    driver = FakeDriver()
    opener = Opener(log)
    kwargs = {} if clock is None else {"clock_ns": clock.ns}

    def make_group(_node):
        if log is not None:
            log.append("group")
        return driver

    group, state, sockets = start(_managed_env(tmp_path, **changes), object(), make_group, opener, **kwargs)
    return group, state, sockets, opener, driver


def _request(op, params, rid="r-1", token=TOKEN):
    req = {"v": "arm-exec/2", "id": rid, "token": token, "op": op, "params": params}
    SCHEMA.validate("ArmRequest", req)
    return json.dumps(req).encode("utf-8")


def _inp(id_, value=None):
    return {"type": "INPUT", "id": id_, "value": value, "metadata": {}}


def _ticks(n):
    return [_inp("tick") for _ in range(n)] + [{"type": "STOP"}]


def _replies(sock):
    return [(parse_strict(data), addr) for data, addr in sock.sent]


def _stamped_state(seq, stamp_ns):
    return encode(JointState(1.0, {"main": ChainState(NAMES, HOME, None)},
                             SourceStamp(seq, stamp_ns, "adapter-1", BOOT)))


def _stamped_status(seq, stamp_ns):
    ee = EndEffectorState("gripper", 1.0, None, None, "idle", None)
    return encode(ArmStatus(1.0, "1.2", "trajectory", None, True, None, None, None, None, None, ee,
                            SourceStamp(seq, stamp_ns, "adapter-1", BOOT)))


# ------------------------------------------------------------------ start


def test_managed_start_binds_the_exec_socket_after_move_group(ref_arm_description_env, tmp_path, boot_id, capsys):
    log = []
    _, state, sockets, opener, _ = _managed(tmp_path, log=log)
    assert log == ["group", ("bind", OPERATOR_PORT), ("bind", EXEC_PORT)]
    assert sockets["exec"] is opener.sockets[EXEC_PORT] and sockets["app"] is None
    out = capsys.readouterr().out
    assert f"arm-exec/2 on 127.0.0.1:{EXEC_PORT}" in out and TOKEN not in out


def test_managed_start_builds_the_server_before_any_request(ref_arm_description_env, tmp_path, boot_id):
    _, state, sockets, _, _ = _managed(tmp_path)
    server = state.exec_server
    assert isinstance(server, ArmExecServer) and server.state is state and server.config is state.exec_config
    assert server.binding == {"robot_id": "robot_1", "boot_id": BOOT, "backend_instance": state.instance_id,
                              "resources": ["arm"]}
    # the server replaced the motion book before anything could be drained: max(HISTORY_SIZE, max_motions) kept
    assert state.book._size == max(HISTORY_SIZE, 40)
    assert sockets["exec"].sent == [] and sockets["exec"].inbox == []


def test_exec_port_in_use_stops_naming_the_address_and_closes_the_operator_socket(ref_arm_description_env, tmp_path,
                                                                                  boot_id):
    opener = Opener(fail_port=EXEC_PORT)
    with pytest.raises(SystemExit) as exc:
        start(_managed_env(tmp_path), object(), lambda n: FakeDriver(), opener)
    assert f"cannot bind 127.0.0.1:{EXEC_PORT}" in str(exc.value) and TOKEN not in str(exc.value)
    assert opener.sockets[OPERATOR_PORT].closed


def test_managed_start_without_a_boot_id_stops_before_connecting(ref_arm_description_env, tmp_path, monkeypatch):
    def no_boot_id():
        raise RuntimeError("source stamping needs a host boot id (scripted)")

    def never(_n):
        raise AssertionError("MoveGroup must not be connected")

    monkeypatch.setattr(arm_command, "host_boot_id", no_boot_id)
    opener = Opener()
    with pytest.raises(SystemExit) as exc:
        start(_managed_env(tmp_path), object(), never, opener)
    assert "boot id" in str(exc.value) and opener.log == []


@pytest.mark.parametrize("env_change,key", [
    ({"ARM_API_APP_PORT": "40002"}, "ARM_API_APP_PORT"),
    ({"ARM_API_OPERATOR_PORT": str(EXEC_PORT)}, "port"),
    ({"DORA_MOVEIT_END_EFFECTOR": "gripper"}, "resources"),
])
def test_managed_start_refusals_bind_nothing(ref_arm_description_env, tmp_path, boot_id, env_change, key):
    opener = Opener()

    def never(_n):
        raise AssertionError("MoveGroup must not be connected")

    with pytest.raises(SystemExit) as exc:
        start({**_managed_env(tmp_path), **env_change}, object(), never, opener)
    assert key in str(exc.value) and TOKEN not in str(exc.value) and opener.log == []


def test_unmanaged_start_has_no_exec_socket_or_server(ref_arm_description_env):
    opener = Opener()
    _, state, sockets = start({"ARM_API_OPERATOR_PORT": "40001", "ARM_API_APP_PORT": "off"}, object(),
                              lambda n: FakeDriver(), opener)
    assert sockets["exec"] is None and state.exec_server is None
    assert opener.log == [("bind", 40001)]


def test_the_server_and_the_node_share_one_monotonic_ns_clock_by_default(ref_arm_description_env, tmp_path,
                                                                        boot_id):
    assert inspect.signature(start).parameters["clock_ns"].default is time.monotonic_ns
    _, state, _, _, _ = _managed(tmp_path)
    assert state.exec_server.clock_ns is time.monotonic_ns


# ------------------------------------------------------------------ serve


def test_replies_go_to_their_sender(ref_arm_description_env, tmp_path, boot_id):
    group, state, sockets, _, _ = _managed(tmp_path)
    exec_sock = sockets["exec"]
    a, b, c = ("127.0.0.1", 50001), ("127.0.0.1", 50002), ("127.0.0.1", 50003)
    exec_sock.inbox += [(_request("describe", {}, "from-a"), a), (_request("describe", {}, "from-b"), b),
                        (_request("describe", {}, "from-c", token="not-the-token"), c)]
    serve(_ticks(1), group, state, sockets)
    replies = _replies(exec_sock)
    assert [(r["id"], addr) for r, addr in replies] == [("from-a", a), ("from-b", b), ("invalid", c)]
    assert exec_sock.sent[2][0] == GENERIC_REPLY
    for reply, _ in replies[:2]:
        SCHEMA.validate("ArmReply", reply)
        SCHEMA.validate("Describe", reply["value"])
        assert reply["value"]["binding"]["backend_instance"] == state.instance_id


def test_drain_reads_at_most_32_requests_per_tick(ref_arm_description_env, tmp_path, boot_id):
    """Ruling B5: at most 32 datagrams are read per tick; the rest wait for the next tick."""
    group, state, sockets, _, _ = _managed(tmp_path)
    exec_sock = sockets["exec"]
    exec_sock.inbox += [(_request("describe", {}, f"d-{i}"), ("127.0.0.1", 50000 + i)) for i in range(40)]
    serve(_ticks(1), group, state, sockets)
    assert len(exec_sock.sent) == 32 and len(exec_sock.inbox) == 8
    serve(_ticks(1), group, state, sockets)
    assert len(exec_sock.sent) == 40 and exec_sock.inbox == []
    assert [r["id"] for r, _ in _replies(exec_sock)] == [f"d-{i}" for i in range(40)]


def test_drain_exec_counts_receive_errors_and_ignores_send_errors(ref_arm_description_env, tmp_path, boot_id):
    _, state, sockets, _, _ = _managed(tmp_path)
    sock = FakeSocket()
    sock.inbox = [ConnectionRefusedError(), (_request("describe", {}, "ok-1"), ("127.0.0.1", 50001))]
    clock = Clock()
    assert drain_exec(sock, state.exec_server, clock.now, clock.ns) == 2
    assert [r["id"] for r, _ in _replies(sock)] == ["ok-1"]
    sock.send_error = OSError("unreachable (scripted)")
    sock.inbox = [(_request("describe", {}, "ok-2"), ("127.0.0.1", 50001)),
                  (_request("describe", {}, "ok-3"), ("127.0.0.1", 50001))]
    assert drain_exec(sock, state.exec_server, clock.now, clock.ns) == 2  # a reply that cannot go is dropped


def test_no_reply_when_the_server_answers_nothing(ref_arm_description_env, tmp_path, boot_id, monkeypatch):
    group, state, sockets, _, _ = _managed(tmp_path)
    monkeypatch.setattr(state.exec_server, "handle", lambda raw, now, now_ns: None)
    sockets["exec"].inbox.append((_request("describe", {}), ("127.0.0.1", 50001)))
    serve(_ticks(1), group, state, sockets)
    assert sockets["exec"].sent == [] and sockets["exec"].inbox == []


def test_each_request_is_handled_at_its_own_clock_reading(ref_arm_description_env, tmp_path, boot_id, monkeypatch):
    """A request is handled with the clocks read after it was received, so a pulse issued just before the drain
    is never in the future of the server's now_ns."""
    clock = Clock(step_ns=1000)
    group, state, sockets, _, _ = _managed(tmp_path, clock=clock)
    seen = []
    real = state.exec_server.handle

    def spy(raw, now, now_ns):
        seen.append(now_ns)
        return real(raw, now, now_ns)

    monkeypatch.setattr(state.exec_server, "handle", spy)
    sockets["exec"].inbox += [(_request("describe", {}, f"d-{i}"), ("127.0.0.1", 50001)) for i in range(3)]
    serve(_ticks(1), group, state, sockets, clock=clock.now)
    assert len(seen) == 3 and seen[0] < seen[1] < seen[2]
    assert set(seen) <= set(clock.ns_reads)


def test_managed_tick_steps_the_server_in_place_of_arm_api(ref_arm_description_env, tmp_path, boot_id, monkeypatch):
    """Never both: arm_api's step runs only inside server.step, once per tick."""
    group, state, sockets, _, _ = _managed(tmp_path)
    node_steps, api_steps, server_steps = [], [], []
    monkeypatch.setattr(arm_command, "step", lambda s, now: node_steps.append(now))
    real_api_step = server_module.api_step
    monkeypatch.setattr(server_module, "api_step", lambda s, now: (api_steps.append(now), real_api_step(s, now)))
    real_step = state.exec_server.step
    monkeypatch.setattr(state.exec_server, "step",
                        lambda now, now_ns: (server_steps.append(now_ns), real_step(now, now_ns)))
    serve(_ticks(3), group, state, sockets)
    assert node_steps == [] and len(server_steps) == 3 and len(api_steps) == 3


def test_unmanaged_tick_runs_arm_api_step(ref_arm_description_env, monkeypatch):
    opener = Opener()
    group, state, sockets = start({"ARM_API_OPERATOR_PORT": "40001", "ARM_API_APP_PORT": "off"}, object(),
                                  lambda n: FakeDriver(), opener)
    node_steps = []
    monkeypatch.setattr(arm_command, "step", lambda s, now: node_steps.append(now))
    serve(_ticks(2), group, state, sockets)
    assert len(node_steps) == 2


def test_arm_streams_are_fed_to_the_server_with_the_node_clock(ref_arm_description_env, tmp_path, boot_id,
                                                              monkeypatch):
    clock = Clock(step_ns=1)
    group, state, sockets, _, driver = _managed(tmp_path, clock=clock)
    fed = []
    real = state.exec_server.on_input

    def spy(input_id, value, now_ns):
        fed.append((input_id, value, now_ns))
        real(input_id, value, now_ns)

    monkeypatch.setattr(state.exec_server, "on_input", spy)
    joint, status = _stamped_state(1, 5), _stamped_status(1, 6)
    events = [_inp("arm_joint_state", joint), _inp("gate_status"), _inp("arm_status", status), _inp("tick"),
              _inp("arm_joint_state", _stamped_state(2, 7)), {"type": "STOP"}]
    serve(events, group, state, sockets, clock=clock.now)
    assert [(i, v) for i, v, _ in fed][:2] == [("arm_joint_state", joint), ("arm_status", status)]
    assert [i for i, _, _ in fed] == ["arm_joint_state", "arm_status", "arm_joint_state"]
    assert all(now_ns in clock.ns_reads for _, _, now_ns in fed)
    seen = [c[1][0].get("id", c[1][0]["type"]) for c in driver.calls if c[0] == "handle_event"]
    assert seen == ["arm_joint_state", "gate_status", "arm_status", "tick", "arm_joint_state", "STOP"]
    assert state.exec_server._sample["arm_joint_state"]["seq"] == "2"  # the samples reached the store


def test_ack_at_ns_comes_from_the_node_clock(ref_arm_description_env, tmp_path, boot_id):
    """One monotonic source: the revoke's ack_at_ns is a reading of the clock the node passes in."""
    clock = Clock(step_ns=10)
    group, state, sockets, _, _ = _managed(tmp_path, clock=clock)
    binding = state.exec_server.binding
    revoke = {"binding": binding, "simulated": True, "operation_id": "rv-1", "control_epoch": "1",
              "kind": "revoke", "stop_revision": "1"}
    sockets["exec"].inbox.append((_request("revoke", revoke), ("127.0.0.1", 50001)))
    serve(_ticks(1), group, state, sockets, clock=clock.now)
    (reply, _), = _replies(sockets["exec"])
    assert reply["ok"], reply
    assert int(reply["value"]["ack_at_ns"]) in clock.ns_reads


def test_the_token_is_never_printed(ref_arm_description_env, tmp_path, boot_id, capsys, monkeypatch):
    group, state, sockets, _, driver = _managed(tmp_path)
    driver.raise_on.add("stop")  # a revoke whose stop raises: the server logs the failure
    binding = state.exec_server.binding
    revoke = {"binding": binding, "simulated": True, "operation_id": "rv-1", "control_epoch": "1",
              "kind": "revoke", "stop_revision": "1"}
    sockets["exec"].inbox += [(_request("revoke", revoke), ("127.0.0.1", 50001)),
                              (_request("describe", {}, token=TOKEN + "x"), ("127.0.0.1", 50001)),
                              (b"{\"token\": \"" + TOKEN.encode() + b"\"", ("127.0.0.1", 50001))]
    serve(_ticks(1), group, state, sockets)
    captured = capsys.readouterr()
    assert TOKEN not in captured.out and TOKEN not in captured.err


def test_serve_on_real_loopback_sockets(ref_arm_description_env, tmp_path, boot_id):
    def ephemeral(_port):
        return make_socket(0)

    group, state, sockets = start(_managed_env(tmp_path), object(), lambda n: FakeDriver(), ephemeral)
    clients = []
    try:
        def events():
            for rid in ("real-1", "real-2"):
                c = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                c.settimeout(1.0)
                c.sendto(_request("describe", {}, rid), sockets["exec"].getsockname())
                clients.append((rid, c))
            time.sleep(0.05)
            yield _inp("tick")
            yield {"type": "STOP"}

        serve(events(), group, state, sockets)
        for rid, c in clients:
            assert parse_strict(c.recv(65535))["id"] == rid
    finally:
        for _, c in clients:
            c.close()
        for s in sockets.values():
            if s is not None:
                s.close()
