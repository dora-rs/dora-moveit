import ast
import json
import re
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
    assert all(re.fullmatch(r"c[0-9a-f]{6}-[0-9]+", r["id"]) for r in server.requests)
    assert len({r["id"] for r in server.requests}) == len(server.requests)
    assert len({r["id"].rsplit("-", 1)[0] for r in server.requests}) == 1  # one prefix per process


def test_two_processes_send_different_ids(raw_server):
    # a restarted client (a new process, maybe with the same pid) must not reuse the ids of the run before
    server = raw_server(lambda req, send: send({"v": 1, "id": req["id"], "ok": True, "result": "ok"}))
    for _ in range(2):
        out = subprocess.run([sys.executable, "-I", arm_client.__file__, "--port", str(server.port), "stop"],
                             capture_output=True, text=True, timeout=30)
        assert out.returncode == 0, out.stderr
    ids = [r["id"] for r in server.requests]
    assert len(ids) == 2 and all(re.fullmatch(r"c[0-9a-f]{6}-1", i) for i in ids), ids
    assert ids[0] != ids[1]


def test_estop_reason_is_cut_to_64_characters(raw_server):
    server = raw_server(lambda req, send: send({"v": 1, "id": req["id"], "ok": True, "result": "ok"}))
    assert ArmClient(server.port).estop("r" * 5000)["ok"]
    assert server.requests[0]["reason"] == "r" * 64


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


def _motion_server(raw_server, lost_polls, final_state="SUCCEEDED"):
    """Acknowledges a motion verb with its request id; leaves the first ``lost_polls`` ``motion`` polls unanswered
    (``None``: every poll), then answers with a record in ``final_state``."""
    polls = []

    def fn(req, send):
        if req["cmd"] == "motion":
            polls.append(req)
            if lost_polls is not None and len(polls) > lost_polls:
                send({"v": 1, "id": req["id"], "cmd": "motion", "ok": True, "result": "ok", "reason": "",
                      "motion": {"motion_id": req["motion_id"], "state": final_state}})
        else:
            send({"v": 1, "id": req["id"], "cmd": req["cmd"], "ok": True, "result": "ok", "reason": "",
                  "motion_id": req.get("motion_id") or req["id"]})

    return raw_server(fn), polls


def test_wait_motion_keeps_polling_after_a_lost_reply(raw_server):
    server, polls = _motion_server(raw_server, lost_polls=2)
    rec = ArmClient(server.port, timeout=0.2).wait_motion("m1", timeout=5.0, poll_s=0.05)
    assert rec == {"motion_id": "m1", "state": "SUCCEEDED"} and len(polls) == 3


def test_wait_motion_without_any_reply_ends_at_the_deadline(raw_server):
    server, polls = _motion_server(raw_server, lost_polls=None)
    t0 = time.monotonic()
    assert ArmClient(server.port, timeout=0.1).wait_motion("m1", timeout=0.5, poll_s=0.05) is None
    assert 0.5 <= time.monotonic() - t0 < 2.0 and len(polls) >= 2


def test_cli_wait_prints_the_ack_first_and_survives_lost_polls(raw_server, capsys):
    server, polls = _motion_server(raw_server, lost_polls=2)
    argv = ["--port", str(server.port), "--timeout", "0.2", "move_relative", "0", "0", "0.01", "--wait", "5"]
    assert main(argv) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2, lines
    ack, done = json.loads(lines[0]), json.loads(lines[1])
    assert ack["ok"] and ack["motion_id"] and "final" not in ack
    assert done["motion_id"] == ack["motion_id"] and done["final"]["state"] == "SUCCEEDED"
    assert len(polls) == 3


def test_cli_wait_without_poll_replies_still_prints_the_motion_id(raw_server, capsys):
    server, _ = _motion_server(raw_server, lost_polls=None)
    argv = ["--port", str(server.port), "--timeout", "0.1", "move_relative", "0", "0", "0.01", "--wait", "0.5"]
    assert main(argv) == 2
    out = capsys.readouterr()
    ack = json.loads(out.out.splitlines()[0])
    assert ack["ok"] and ack["motion_id"]
    assert json.loads(out.out.splitlines()[-1])["final"] is None
    assert ack["motion_id"] in out.err and "did not end" in out.err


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
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["final"]["state"] == "SUCCEEDED"
    server.driver.exec_answer = False
    assert main(["--port", str(server.port), "move_named", "ready", "--wait", "5"]) == 1
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["final"]["state"] == "ABORTED"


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
