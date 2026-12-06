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
