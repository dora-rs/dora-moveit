import ast
import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from dora_moveit.arm_api.server import step
from dora_moveit.arm_api.udp import drain, make_socket
from dora_moveit.tools import arm_client
from dora_moveit.tools.arm_client import ArmApiError, ArmClient, main

from .conftest import HOME, fresh_gate, make_state

READY = [0.0, 0.5, -0.5, 1.0]


class _Thread(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stopped = threading.Event()


def _serve(state, port_kind):
    sock = make_socket(0)
    thread = _Thread()

    def run():
        while not thread.stopped.is_set():
            now = time.monotonic()
            fresh_gate(state, now)
            drain(sock, port_kind, state, now)
            step(state, now)
            time.sleep(0.01)

    thread.run = run
    thread.start()
    return SimpleNamespace(port=sock.getsockname()[1], driver=state.driver, state=state), thread, sock


@pytest.fixture
def server(ref_arm_description_env):
    s, thread, sock = _serve(make_state(), "app")
    yield s
    thread.stopped.set()
    thread.join()
    sock.close()


@pytest.fixture
def operator_server(ref_arm_description_env):
    s, thread, sock = _serve(make_state(), "operator")
    yield s
    thread.stopped.set()
    thread.join()
    sock.close()


@pytest.fixture
def raw_server():
    """``serve(fn)``: a UDP socket whose thread calls ``fn(request, send)`` for each datagram; ``send(obj)`` replies."""
    made = []

    def serve(fn):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("127.0.0.1", 0))
        sock.settimeout(0.05)
        thread = _Thread()
        requests = []

        def run():
            while not thread.stopped.is_set():
                try:
                    data, sender = sock.recvfrom(65536)
                except socket.timeout:
                    continue
                try:
                    req = json.loads(data)
                except ValueError:
                    continue
                requests.append(req)
                fn(req, lambda obj: sock.sendto(obj if isinstance(obj, bytes) else json.dumps(obj).encode(), sender))

        thread.run = run
        thread.start()
        made.append((thread, sock))
        return SimpleNamespace(port=sock.getsockname()[1], requests=requests)

    yield serve
    for thread, sock in made:
        thread.stopped.set()
        thread.join()
        sock.close()


def _silent_port():
    silent = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    silent.bind(("127.0.0.1", 0))
    return silent


def test_client_against_the_server_core(server):
    c = ArmClient(server.port)
    assert c.capabilities()["api"] == "arm_api"
    assert c.status()["robot"]
    server.driver.plan_answer = (True, [HOME, READY], "")
    server.driver.exec_answer = True
    r = c.move_named("ready", motion_id="m1")
    assert r["ok"] and r["motion_id"] == "m1"
    assert c.wait_motion("m1", timeout=5.0)["state"] == "SUCCEEDED"
    assert c.release()["result"] == "not_allowed"


def test_no_reply_raises():
    silent = _silent_port()
    with pytest.raises(ArmApiError):
        ArmClient(silent.getsockname()[1], timeout=0.2).status()
    silent.close()


def test_reply_with_another_id_is_skipped(raw_server):
    def fn(req, send):
        send({"v": 1, "id": "other", "ok": True, "result": "ok", "tag": "wrong"})
        send({"v": 1, "id": req["id"], "ok": True, "result": "ok", "tag": "right"})

    assert ArmClient(raw_server(fn).port).request("stop")["tag"] == "right"


def test_reply_with_null_id_is_accepted(raw_server):
    def fn(req, send):
        send({"v": 1, "id": None, "cmd": "estop", "ok": True, "result": "ok"})

    assert ArmClient(raw_server(fn).port).estop("x")["ok"] is True


def test_non_json_reply_raises(raw_server):
    server = raw_server(lambda req, send: send(b"not json"))
    with pytest.raises(ArmApiError, match="not JSON"):
        ArmClient(server.port).request("stop")


def test_fields_sent(raw_server):
    server = raw_server(lambda req, send: send({"v": 1, "id": req["id"], "ok": True, "result": "ok"}))
    c = ArmClient(server.port)
    c.move_pose([1, 2, 3], [0, 0, 0, 1])
    c.gripper(0.5)
    c.stop()
    c.estop("x")
    c.move_named("home", plan_only=True)
    c.move_relative(dz=0.02, motion_id="r")
    c.move_joints(positions=[0.1, 0.2])
    c.gripper_close(effort=0.3)
    sent = [{k: v for k, v in r.items() if k != "id"} for r in server.requests]
    assert sent == [
        {"cmd": "move_pose", "position": [1, 2, 3], "orientation": [0, 0, 0, 1]},
        {"cmd": "gripper", "position": 0.5},
        {"cmd": "stop"},
        {"cmd": "estop", "reason": "x"},
        {"cmd": "move_named", "name": "home", "plan_only": True},
        {"cmd": "move_relative", "dx": 0.0, "dy": 0.0, "dz": 0.02, "motion_id": "r"},
        {"cmd": "move_joints", "positions": [0.1, 0.2]},
        {"cmd": "gripper_close", "effort": 0.3},
    ]
    assert all(r["id"].startswith("c") for r in server.requests)
    assert len({r["id"] for r in server.requests}) == len(server.requests)


def test_two_clients_in_one_process_send_different_ids(server):
    server.driver.plan_answer = (True, [HOME, READY], "")
    server.driver.exec_answer = True
    first = ArmClient(server.port).move_named("ready")
    assert first["ok"] and ArmClient(server.port).wait_motion(first["motion_id"], timeout=5.0)["state"] == "SUCCEEDED"
    second = ArmClient(server.port).move_named("ready")
    assert second["ok"], second
    assert second["motion_id"] != first["motion_id"]


def test_wait_motion_times_out(server):
    c = ArmClient(server.port)
    assert c.move_named("ready", motion_id="m1")["ok"]  # the plan is never answered
    assert c.wait_motion("m1", timeout=0.3, poll_s=0.05) is None


def test_cli_exit_codes(server, capsys):
    p = str(server.port)
    assert main(["--port", p, "status"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert main(["--port", p, "release"]) == 1
    assert json.loads(capsys.readouterr().out)["result"] == "not_allowed"
    silent = _silent_port()
    assert main(["--port", str(silent.getsockname()[1]), "--timeout", "0.2", "status"]) == 2
    silent.close()
    assert "arm_client:" in capsys.readouterr().err


def test_cli_operator_flag(operator_server, monkeypatch):
    monkeypatch.setenv("ARM_API_OPERATOR_PORT", str(operator_server.port))
    assert main(["--operator", "release"]) == 0


def test_cli_wait(server, capsys):
    server.driver.plan_answer = (True, [HOME, READY], "")
    server.driver.exec_answer = True
    assert main(["--port", str(server.port), "move_named", "ready", "--wait", "5"]) == 0
    assert json.loads(capsys.readouterr().out)["final"]["state"] == "SUCCEEDED"
    server.driver.exec_answer = False
    assert main(["--port", str(server.port), "move_named", "ready", "--wait", "5"]) == 1
    assert json.loads(capsys.readouterr().out)["final"]["state"] == "ABORTED"


def test_cli_wait_timeout_is_2(server, capsys):
    assert main(["--port", str(server.port), "move_named", "ready", "--wait", "0.3"]) == 2
    assert "did not end" in capsys.readouterr().err


def test_default_ports_from_env(monkeypatch):
    monkeypatch.setenv("ARM_API_APP_PORT", "12345")
    assert ArmClient().port == 12345
    monkeypatch.setenv("ARM_API_APP_PORT", "off")
    assert ArmClient().port == 9989


def test_standard_library_only():
    tree = ast.parse(Path(arm_client.__file__).read_text())
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | \
            {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert names <= set(sys.stdlib_module_names), names - set(sys.stdlib_module_names)


def test_runs_as_a_standalone_file(tmp_path):
    copy = tmp_path / "arm_client.py"
    copy.write_text(Path(arm_client.__file__).read_text())
    out = subprocess.run([sys.executable, "-I", str(copy), "--help"], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0 and "usage:" in out.stdout
