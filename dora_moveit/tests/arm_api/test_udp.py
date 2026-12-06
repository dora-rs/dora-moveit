import json
import socket
import time

import pytest

from dora_moveit.arm_api.udp import drain, make_socket

from .conftest import state  # noqa: F401  (fixture)


@pytest.fixture
def server():
    s = make_socket(0)
    yield s
    s.close()


def _client(server_sock, payload: bytes, timeout=1.0):
    c = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    c.settimeout(timeout)
    c.sendto(payload, server_sock.getsockname())
    return c


def test_binds_loopback_only(server):
    assert server.getsockname()[0] == "127.0.0.1"


def test_drain_answers_each_datagram(state, server):
    c = _client(server, b'{"cmd": "status", "id": "a"}')
    c.sendto(b'{"cmd": "status", "id": "b"}', server.getsockname())
    time.sleep(0.05)
    assert drain(server, "app", state, 0.0) == 2
    assert [json.loads(c.recv(65535))["id"] for _ in range(2)] == ["a", "b"]


def test_oversize_datagram_is_bad_request(state, server):
    c = _client(server, b'{"cmd": "status", "pad": "' + b"x" * 5000 + b'"}')
    time.sleep(0.05)
    drain(server, "app", state, 0.0)
    reply = json.loads(c.recv(65535))
    assert reply["result"] == "bad_request"
    assert "4096" in reply["reason"]


@pytest.mark.parametrize("payload", [b"[" * 3000, b"\xff\xfe"])
def test_hostile_datagrams_are_answered_not_raised(state, server, payload):
    c = _client(server, payload)
    time.sleep(0.05)
    assert drain(server, "app", state, 0.0) == 1
    assert json.loads(c.recv(65535))["result"] == "bad_request"


def test_deeply_nested_request_is_answered_not_raised(state, server):
    # Whether json can parse this depth depends on the Python version (3.11 raises RecursionError, 3.12 parses it),
    # so the answer is bad_request where it cannot and the status reply where it can; either way it is answered.
    payload = b'{"cmd": "status", "n": ' + b"[" * 1500 + b"]" * 1500 + b"}"
    try:
        json.loads(payload)
        expected = "ok"
    except RecursionError:
        expected = "bad_request"
    c = _client(server, payload)
    time.sleep(0.05)
    assert drain(server, "app", state, 0.0) == 1
    assert json.loads(c.recv(65535))["result"] == expected


def test_no_reply_when_the_driver_raises(state, server):
    state.driver.raise_on = {"stop"}
    c = _client(server, b'{"cmd": "stop"}', timeout=0.2)
    time.sleep(0.05)
    assert drain(server, "app", state, 0.0) == 1
    with pytest.raises(socket.timeout):
        c.recv(65535)


def test_at_most_64_per_drain(state, server):
    c = _client(server, b'{"cmd": "status"}')
    for _ in range(69):
        c.sendto(b'{"cmd": "status"}', server.getsockname())
    time.sleep(0.1)
    assert drain(server, "app", state, 0.0) == 64
    assert drain(server, "app", state, 0.0) == 6


def test_lone_surrogate_cmd_is_answered_and_the_next_request_too(state, server):
    c = _client(server, b'{"cmd": "\\ud800"}')
    c.sendto(b'{"cmd": "status", "id": "n"}', server.getsockname())
    time.sleep(0.05)
    assert drain(server, "app", state, 0.0) == 2
    first = json.loads(c.recv(65535))
    assert first["result"] == "bad_request" and first["cmd"] is None
    assert json.loads(c.recv(65535))["id"] == "n"


def test_recv_error_does_not_stop_the_drain(state, server):
    c = _client(server, b'{"cmd": "status", "id": "a"}')
    c.sendto(b'{"cmd": "status", "id": "b"}', server.getsockname())
    time.sleep(0.05)

    class Flaky:
        def __init__(self, sock):
            self.sock, self.failed = sock, False

        def recvfrom(self, n):
            if not self.failed:
                self.failed = True
                raise ConnectionRefusedError()
            return self.sock.recvfrom(n)

        def sendto(self, *a):
            return self.sock.sendto(*a)

    drain(Flaky(server), "app", state, 0.0)
    assert [json.loads(c.recv(65535))["id"] for _ in range(2)] == ["a", "b"]
