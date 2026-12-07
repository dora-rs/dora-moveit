import importlib
import json
import socket
import time

import pytest

from dora_moveit.arm_api.udp import make_socket
from dora_moveit.nodes.arm_command import serve, start

from .conftest import FakeDriver

ENV = {"ARM_API_OPERATOR_PORT": "40001", "ARM_API_APP_PORT": "40002"}


def _ask(sock, **msg):
    c = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    c.settimeout(1.0)
    c.sendto(json.dumps(msg).encode(), sock.getsockname())
    time.sleep(0.05)
    return c


def _inp(id_):
    return {"type": "INPUT", "id": id_, "value": None, "metadata": {}}


def _open_ephemeral(_port):
    return make_socket(0)


def _closing(sockets):
    for s in sockets.values():
        if s is not None:
            s.close()


def test_entry_has_main():
    assert callable(importlib.import_module("dora_moveit.nodes.arm_command").main)


def test_serve_routes_events_and_drains_on_tick(ref_arm_description_env):
    driver = FakeDriver()
    group, state, sockets = start(ENV, object(), lambda n: driver, _open_ephemeral)
    client = None
    try:
        def events():
            nonlocal client
            yield _inp("arm_joint_state")
            yield _inp("gate_status")
            client = _ask(sockets["app"], cmd="status", id="s1")
            yield _inp("tick")
            yield {"type": "STOP"}

        serve(events(), group, state, sockets)
        seen = [c[1][0] for c in driver.calls if c[0] == "handle_event"]
        assert [e.get("id", e["type"]) for e in seen] == ["arm_joint_state", "gate_status", "tick", "STOP"]
        assert {"arm_joint_state", "gate_status"} <= set(state.stamps)
        assert json.loads(client.recv(65535))["id"] == "s1"
    finally:
        _closing(sockets)


def test_one_clock_feeds_stamps_and_requests(ref_arm_description_env):
    """A gate_status noted then a gated request on the next tick must not read as gate_unknown."""
    driver = FakeDriver()
    group, state, sockets = start(ENV, object(), lambda n: driver, _open_ephemeral)
    clock_value = [5000.0]  # far from time.time() and from time.monotonic()
    client = None
    try:
        fresh = {"stamp": 1.0, "mode": "local", "latched": False, "latch_reason": None, "dropped": 0,
                 "last_drop": None, "adapter": None}
        driver.gate = fresh

        def events():
            nonlocal client
            yield _inp("gate_status")
            clock_value[0] += 0.1
            client = _ask(sockets["app"], cmd="move_named", name="nowhere", id="g1")
            yield _inp("tick")
            yield {"type": "STOP"}

        serve(events(), group, state, sockets, clock=lambda: clock_value[0])
        assert json.loads(client.recv(65535))["result"] != "gate_unknown"
    finally:
        _closing(sockets)


def test_sockets_are_bound_after_move_group_connects(ref_arm_description_env):
    log = []

    def fake(_node):
        log.append("group")
        return FakeDriver()

    def spy(_port):
        log.append("bind")
        return make_socket(0)

    _, _, sockets = start(ENV, object(), fake, spy)
    _closing(sockets)
    assert log == ["group", "bind", "bind"]

    log.clear()
    _, _, sockets = start({**ENV, "ARM_API_APP_PORT": "off"}, object(), fake, spy)
    _closing(sockets)
    assert log == ["group", "bind"]
    assert sockets["app"] is None


def test_bad_env_stops_with_the_variable_named(ref_arm_description_env):
    calls = []
    with pytest.raises(SystemExit) as exc:
        start({"ARM_API_OPERATOR_PORT": "40001", "ARM_API_APP_PORT": "40001"}, object(),
              lambda n: calls.append(n), _open_ephemeral)
    assert "ARM_API_APP_PORT" in str(exc.value)
    assert calls == []


def test_app_port_off_serves_the_operator_port_only(ref_arm_description_env, capsys):
    driver = FakeDriver()
    group, state, sockets = start({**ENV, "ARM_API_APP_PORT": "off"}, object(), lambda n: driver, _open_ephemeral)
    assert "app port off" in capsys.readouterr().out
    assert sockets["app"] is None
    clients = []
    try:
        def events():
            clients.append(_ask(sockets["operator"], cmd="capabilities"))
            clients.append(_ask(sockets["operator"], cmd="release"))
            yield _inp("tick")
            yield {"type": "STOP"}

        serve(events(), group, state, sockets)
        caps = json.loads(clients[0].recv(65535))["capabilities"]
        assert caps["ports"]["app"] is None
        assert caps["ports"]["operator"] == 40001
        assert json.loads(clients[1].recv(65535))["result"] != "not_allowed"
    finally:
        _closing(sockets)


def test_port_in_use_stops_with_the_address_named(ref_arm_description_env):
    held = make_socket(0)
    opened = []

    def opener(p):
        s = make_socket(0) if p == 40001 else make_socket(held.getsockname()[1])
        opened.append(s)
        return s

    try:
        with pytest.raises(SystemExit) as exc:
            start(ENV, object(), lambda n: FakeDriver(), opener)
        assert "cannot bind 127.0.0.1:40002" in str(exc.value)
        assert opened[0].fileno() == -1  # the operator socket was closed
    finally:
        held.close()


# ------------------------------------------------------------------ managed mode start

EXEC_TOKEN = "synthetic-token-not-a-secret-0123"


def _exec_file(tmp_path, **changes):
    data = {"protocol": "arm-exec/2", "port": 40003, "token": EXEC_TOKEN, "robot_id": "robot_1",
            "resources": ["arm"], "simulated": True, "max_pending": 8, "max_motions": 32,
            "health_max_ttl_ns": "7000000", "lease_max_ttl_ns": "9000000"}
    data.update(changes)
    p = tmp_path / "exec.json"
    p.write_text(json.dumps(data))
    return str(p)


def _managed_env(tmp_path, **changes):
    return {"ARM_API_OPERATOR_PORT": "40001", "ARM_API_APP_PORT": "off",
            "ARM_EXEC_CONFIG": _exec_file(tmp_path, **changes)}


def test_managed_start_loads_the_config_and_refuses_motion(ref_arm_description_env, tmp_path):
    group, state, sockets = start(_managed_env(tmp_path), object(), lambda n: FakeDriver(), _open_ephemeral)
    try:
        assert state.config.managed and state.exec_config.robot_id == "robot_1"
        assert sockets["app"] is None and EXEC_TOKEN not in repr(state.exec_config)
    finally:
        _closing(sockets)


@pytest.mark.parametrize("env_change,key", [
    ({"ARM_API_APP_PORT": "40002"}, "ARM_API_APP_PORT"),
    ({"ARM_API_OPERATOR_PORT": "40003"}, "port"),
    ({"DORA_MOVEIT_END_EFFECTOR": "gripper"}, "resources"),
])
def test_managed_start_refusals_name_the_key_before_connecting(ref_arm_description_env, tmp_path, env_change, key):
    env = {**_managed_env(tmp_path), **env_change}

    def never(_n):
        raise AssertionError("MoveGroup must not be connected")

    with pytest.raises(SystemExit) as e:
        start(env, object(), never, _open_ephemeral)
    assert key in str(e.value) and EXEC_TOKEN not in str(e.value)


def test_managed_start_refuses_a_bad_file(ref_arm_description_env, tmp_path):
    env = _managed_env(tmp_path, max_motions=3)
    with pytest.raises(SystemExit, match="max_motions") as e:
        start(env, object(), lambda n: FakeDriver(), _open_ephemeral)
    assert EXEC_TOKEN not in str(e.value)
    env["ARM_EXEC_CONFIG"] = str(tmp_path / "absent.json")
    with pytest.raises(SystemExit, match="ARM_EXEC_CONFIG"):
        start(env, object(), lambda n: FakeDriver(), _open_ephemeral)


def test_unmanaged_start_has_no_exec_config(ref_arm_description_env):
    group, state, sockets = start(ENV, object(), lambda n: FakeDriver(), _open_ephemeral)
    try:
        assert state.exec_config is None and state.config.managed is False
    finally:
        _closing(sockets)
