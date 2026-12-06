"""The arm_api suite without dora: rendering, adapter choice, ports, SKIPs, the paired request, the warm-up and
the command line."""

import json
import re
import shutil
import socket
import subprocess
import sys
import threading

import pytest
import yaml

from dora_moveit.conformance import REF_ARM_PACKAGE
from dora_moveit.conformance.arm_api import suite
from dora_moveit.arm_api.capabilities import commandable_chain
from dora_moveit.conformance.arm_api.checks import API_TIMEOUT_S, ARM_API_IDS, MOTION_IDS, WARM_UP_TIMEOUT_S
from dora_moveit.description.package import load_package
from dora_moveit.tools.arm_client import ArmApiError, ArmClient

RUN = [sys.executable, "-m", "dora_moveit.conformance.cli", "arm-api"]


def _copy_ref(tmp_path, edit):
    root = tmp_path / "pkg"
    shutil.copytree(REF_ARM_PACKAGE, root, ignore=shutil.ignore_patterns("__pycache__"))
    p = root / "dora_moveit_package.yaml"
    data = yaml.safe_load(p.read_text())
    edit(data["provides"])
    p.write_text(yaml.safe_dump(data, sort_keys=False))
    return root


def _app(rendered):
    return next(n for n in rendered.dataflow["nodes"] if n["id"] == "app")


def test_render_arm_api_flows(tmp_path):
    ws = tmp_path / "ws"
    motion = suite.render_arm_api([REF_ARM_PACKAGE], "ref_sim", ws, 4001, 4002, "arm_api_ref_arm")
    app = _app(motion)
    assert app["args"] == "-m dora_moveit.nodes.arm_command"
    assert app["env"]["ARM_API_OPERATOR_PORT"] == "4001" and app["env"]["ARM_API_APP_PORT"] == "4002"
    assert "DORA_MOVEIT_END_EFFECTOR" not in app["env"]
    assert motion.record["adapter"]["name"] == "ref_sim" and motion.name == "arm_api_ref_arm"
    fake = suite.render_arm_api([REF_ARM_PACKAGE], "ref_fake", ws, 4001, None, "arm_api_fake_ref_arm")
    env = _app(fake)["env"]
    assert env["DORA_MOVEIT_END_EFFECTOR"] == "gripper" and env["ARM_API_APP_PORT"] == "off"
    assert env["ARM_API_OPERATOR_PORT"] == "4001"


def test_find_fake(tmp_path):
    pkg, adapter = suite.find_fake([load_package(REF_ARM_PACKAGE)], "ref_arm")
    assert adapter.name == "ref_fake" and pkg.name == "ref-arm-package"

    def no_gripper(p):
        p["adapters"]["ref_fake"].pop("end_effector")

    plain = _copy_ref(tmp_path / "a", no_gripper)
    assert suite.find_fake([load_package(plain)], "ref_arm")[1].name == "ref_fake"

    def gripper_on_second(p):
        p["adapters"]["ref_fake"].pop("end_effector")
        p["adapters"]["ref_fake2"] = dict(p["adapters"]["ref_fake"], end_effector={"kind": "gripper"})

    second = _copy_ref(tmp_path / "b", gripper_on_second)
    assert suite.find_fake([load_package(second)], "ref_arm")[1].name == "ref_fake2"

    def no_fakes(p):
        p["adapters"].pop("ref_fake")
        p["flows"].pop("ref_fake")

    assert suite.find_fake([load_package(_copy_ref(tmp_path / "c", no_fakes))], "ref_arm") is None
    assert suite.find_fake([load_package(REF_ARM_PACKAGE)], "other_arm") is None


def test_free_udp_port():
    ports = [suite.free_udp_port(), suite.free_udp_port()]
    for port in ports:
        assert 0 < port < 65536
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.bind(("127.0.0.1", port))
        finally:
            s.close()


def test_everything_skips_without_adapters(tmp_path, monkeypatch):
    def read_only(p):
        for name in ("ref_fake", "ref_sim"):
            p["adapters"].pop(name)
            p["flows"].pop(name)

    pkg = _copy_ref(tmp_path, read_only)

    def no_dora(*args, **kwargs):
        raise AssertionError("no dataflow may start")

    monkeypatch.setattr(suite, "find_dora", no_dora)
    monkeypatch.setattr(suite, "start_dataflow", no_dora)
    work = tmp_path / "work"
    out = suite.run_arm_api([pkg], "ref_arm", tmp_path / "ws", work, log=lambda s: None)
    assert [c["id"] for c in out["checks"]] == list(ARM_API_IDS)
    assert all(c["status"] == "SKIP" and c["detail"] for c in out["checks"]), out["checks"]
    assert out["runs"] == [] and out["flows"] == {}
    rep = json.loads((work / "arm_api" / "report.json").read_text())
    assert rep["arm"] == "ref_arm" and rep["checks"] == out["checks"]


def test_stop_dataflow_interrupts_a_running_process():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ended = suite.stop_dataflow(proc)
    assert ended["stopped"] == "interrupt" and ended["exit_code"] is not None
    done = subprocess.Popen([sys.executable, "-c", "pass"])
    done.wait()
    assert suite.stop_dataflow(done) == {"exit_code": 0, "stopped": "self"}


def _silent():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    return s


def test_fake_checks_without_a_reply_fail_and_without_a_gripper_skip():
    op, off = _silent(), _silent()
    try:
        desc = load_package(REF_ARM_PACKAGE).arm("ref_arm")
        client = ArmClient(op.getsockname()[1], timeout=0.2)
        checks = suite.fake_checks(client, off.getsockname()[1], desc, end_effector=None)
    finally:
        op.close()
        off.close()
    assert [c.id for c in checks] == ["arm_api.app_port_off", "arm_api.gripper", "arm_api.gripper_busy"]
    assert checks[0].status == "FAIL" and "no reply" in checks[0].detail
    assert [c.status for c in checks[1:]] == ["SKIP", "SKIP"] and "gripper" in checks[1].detail


def test_request_pair_sends_both_before_reading():
    srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    srv.bind(("127.0.0.1", 0))
    srv.settimeout(5.0)
    seen = []

    def serve():
        # read both requests first, then answer them in reverse order: the client must match replies by id
        got = [srv.recvfrom(65536) for _ in range(2)]
        seen.extend((json.loads(data), sender) for data, sender in got)
        for data, sender in reversed(got):
            req = json.loads(data)
            srv.sendto(json.dumps({"v": 1, "id": req["id"], "cmd": req["cmd"], "result": "ok"}).encode(), sender)

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    try:
        first, second = suite.request_pair(srv.getsockname()[1], ("move_pose", {"position": [0.1, 0.2, 0.3]}),
                                           ("stop", {}))
    finally:
        t.join(5.0)
        srv.close()
    assert [r["cmd"] for r, _ in seen] == ["move_pose", "stop"]
    assert seen[0][1] == seen[1][1]  # one socket
    assert seen[0][0]["position"] == [0.1, 0.2, 0.3] and seen[0][0]["id"] != seen[1][0]["id"]
    assert (first["cmd"], first["id"]) == ("move_pose", seen[0][0]["id"])
    assert (second["cmd"], second["id"]) == ("stop", seen[1][0]["id"])
    assert all(re.fullmatch(r"p[0-9a-f]{6}-[0-9]+", r["id"]) for r, _ in seen)


def test_request_pair_ids_differ_between_processes():
    code = "from dora_moveit.conformance.arm_api import suite; print(suite._PAIR_PREFIX)"
    got = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=True)
           .stdout.strip() for _ in range(2)]
    assert all(re.fullmatch(r"p[0-9a-f]{6}", p) for p in got) and got[0] != got[1], got


def test_request_pair_without_a_reply_raises():
    silent = _silent()
    try:
        with pytest.raises(ArmApiError):
            suite.request_pair(silent.getsockname()[1], ("stop", {}), ("stop", {}), timeout=0.2)
    finally:
        silent.close()


class _FakeApp:
    """Enough of arm_command's operator port for the warm-up: a plan-only motion ends at once, a real one is planning,
    then executing, and ends when stopped (or after a few polls); a gripper motion ends on the next poll;
    stop, estop and release act on the gate at once. Every request is kept in ``log``."""

    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.settimeout(0.2)
        self.port = self.sock.getsockname()[1]
        self.log, self.records = [], {}
        self.arm, self.grip = None, None
        self.gate = {"latched": False, "stop": None, "estop_state": None}
        self.stops = 0
        self.running = True
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def close(self):
        self.running = False
        self.thread.join(5.0)
        self.sock.close()

    def _serve(self):
        while self.running:
            try:
                data, sender = self.sock.recvfrom(65536)
            except socket.timeout:
                continue
            req = json.loads(data)
            reply = {"v": 1, "id": req["id"], "ok": True, "result": "ok", **self._handle(req)}
            self.sock.sendto(json.dumps(reply).encode(), sender)

    def _record(self, req, resource):
        plan_only = bool(req.get("plan_only"))
        rec = {"motion_id": req["motion_id"], "cmd": req["cmd"], "resource": resource,
               "state": "SUCCEEDED" if plan_only else "ACTIVE", "phase": "done" if plan_only else "planning",
               "plan_only": plan_only, "executed": False, "reason": "", "polls": 0}
        self.records[rec["motion_id"]] = rec
        return rec

    def _advance(self):
        rec = self.arm
        if rec is not None and rec["state"] == "ACTIVE":
            rec["polls"] += 1
            if rec["polls"] >= 2:
                rec["phase"], rec["executed"] = "executing", True
            if rec["polls"] >= 50:
                rec["state"], rec["phase"] = "SUCCEEDED", "done"
        if self.grip is not None and self.grip["state"] == "ACTIVE":
            self.grip.update(state="SUCCEEDED", phase="done", result="reached")

    def _handle(self, req):
        self.log.append(req)
        cmd = req["cmd"]
        if cmd == "status":
            self._advance()
            return {"status": {"joints": {"names": ["j1", "j2", "j3", "j4"], "positions": [0.0, 0.0, 0.0, 0.0]},
                               "tool_pose": {"position": [0.12, 0.0, 0.7], "orientation": [0.0, 0.0, 0.0, 1.0]},
                               "motion": self.arm, "gripper_motion": self.grip, "gate": dict(self.gate)}}
        if cmd == "motion":
            self._advance()
            return {"motion": self.records.get(req["motion_id"])}
        if cmd in ("move_named", "move_joints", "move_pose"):
            self.arm = self._record(req, "arm")
            return {"motion_id": req["motion_id"]}
        if cmd.startswith("gripper"):
            self.grip = self._record(req, "gripper")
            return {"motion_id": req["motion_id"]}
        if cmd == "stop":
            for rec in (self.arm, self.grip):
                if rec is not None and rec["state"] == "ACTIVE":
                    rec.update(state="CANCELED", reason="user", phase="done")
            self.stops += 1
            self.gate["stop"] = {"id": f"s{self.stops}", "state": "confirmed"}
            return {}
        if cmd == "estop":
            self.gate.update(latched=True, estop_state="confirmed")
            return {}
        if cmd == "release":
            self.gate.update(latched=False, estop_state=None)
            return {}
        return {"ok": False, "result": "refused", "reason": "unknown_cmd"}


def _commands(log):
    return [r for r in log if r["cmd"] not in ("status", "motion", "capabilities")]


def test_warm_up_motion_exercises_every_path_once():
    app = _FakeApp()
    try:
        chain = commandable_chain(load_package(REF_ARM_PACKAGE).arm("ref_arm"))
        done = suite.warm_up_motion(app.port, chain, timeout=2.0)
    finally:
        app.close()
    sent = _commands(app.log)
    assert [r["cmd"] for r in sent] == ["move_named", "move_pose", "move_named", "stop", "estop", "release"], sent
    assert [bool(r.get("plan_only")) for r in sent[:3]] == [True, True, False]
    assert sent[1]["position"] == [0.12, 0.0, 0.7]  # the current tool position: the IK path
    assert "motion_id" not in sent[3]  # a plain stop, sent once the motion executes
    assert app.records[sent[2]["motion_id"]]["state"] == "CANCELED"
    ids = [r["motion_id"] for r in sent[:3]]
    assert all(i.startswith("aa-warm-") for i in ids) and len(set(ids)) == 3
    assert not app.gate["latched"]
    assert "plan" in done and "stop" in done and "release" in done


def test_warm_up_gripper_waits_for_the_command_to_end():
    app = _FakeApp()
    try:
        done = suite.warm_up_gripper(app.port, timeout=2.0)
    finally:
        app.close()
    sent = _commands(app.log)
    assert len(sent) == 1 and sent[0]["cmd"].startswith("gripper") and sent[0]["motion_id"].startswith("aa-warm-")
    assert app.records[sent[0]["motion_id"]]["state"] == "SUCCEEDED"
    assert any(r["cmd"] in ("motion", "status") for r in app.log[1:])
    assert sent[0]["cmd"] in done


def test_warm_up_without_a_reply_fails():
    silent = _silent()
    try:
        chain = commandable_chain(load_package(REF_ARM_PACKAGE).arm("ref_arm"))
        with pytest.raises(suite.WarmUpError, match="no reply"):
            suite.warm_up_motion(silent.getsockname()[1], chain, timeout=0.2)
        with pytest.raises(suite.WarmUpError, match="no reply"):
            suite.warm_up_gripper(silent.getsockname()[1], timeout=0.2)
    finally:
        silent.close()


def test_warm_up_waits_with_a_generous_reply_timeout():
    assert WARM_UP_TIMEOUT_S >= 5.0 > API_TIMEOUT_S == 1.0


def test_a_failed_warm_up_fails_every_id_of_its_run(tmp_path, monkeypatch):
    class Proc:
        returncode = 0

        def poll(self):
            return None

    monkeypatch.setattr(suite, "start_dataflow", lambda *a, **k: Proc())
    monkeypatch.setattr(suite, "stop_dataflow", lambda proc: {"exit_code": 0, "stopped": "interrupt"})
    monkeypatch.setattr(suite, "boot", lambda op, proc: ({"instance_id": "x"}, "arm_command up after 1 s"))

    def warm(port):
        raise suite.WarmUpError("estop: the gate was not latched within 30 s")

    def body(op, caps):
        raise AssertionError("no check may run after a failed warm-up")

    report = {"flows": {}, "runs": []}
    pkgs = suite.with_arm_command([REF_ARM_PACKAGE])
    adapter = pkgs[0].adapters["ref_sim"]
    lines = []
    checks, caps = suite._run_flow(report, pkgs, adapter, "arm_api_ref_arm", tmp_path / "ws", tmp_path / "out",
                                   "dora", {}, 4001, 4002, MOTION_IDS, body, lines.append, warm=warm)
    assert [c.id for c in checks] == list(MOTION_IDS)
    assert all(c.status == "FAIL" and c.detail == "not run: warm-up: estop: the gate was not latched within 30 s"
               for c in checks), checks
    assert any("warm-up" in line for line in lines) and len(report["runs"]) == 1
    assert caps == {"instance_id": "x"}  # the boot's capabilities: the fake run still compares its instance_id


def test_cli_usage_errors(tmp_path):
    ws = ["--workspace", str(tmp_path / "ws")]
    got = subprocess.run([*RUN, "--package", "builtin:ref_arm", *ws], capture_output=True, text=True)
    assert got.returncode == 2 and "--arm" in got.stderr, got.stderr
    for extra, words in ((["--package", "builtin:nope", "--arm", "ref_arm"], "unknown builtin package"),
                         (["--package", "builtin:ref_arm", "--arm", "no_such_arm"], "not provided"),
                         (["--package", "builtin:ref_arm", "--arm", "ref_arm", "--operator-port", "5000",
                           "--app-port", "5000"], "must differ"),
                         (["--package", "builtin:ref_arm", "--arm", "ref_arm", "--app-port", "70000"], "65535")):
        got = subprocess.run([*RUN, *extra, *ws], capture_output=True, text=True)
        assert got.returncode == 2 and words in got.stderr, (extra, got.stdout, got.stderr)
    assert not (tmp_path / "ws").exists()


def test_cli_prints_every_check_and_the_verdict(tmp_path):
    def read_only(p):
        for name in ("ref_fake", "ref_sim"):
            p["adapters"].pop(name)
            p["flows"].pop(name)

    pkg = _copy_ref(tmp_path, read_only)
    ws = tmp_path / "ws"
    got = subprocess.run([*RUN, "--package", str(pkg), "--arm", "ref_arm", "--workspace", str(ws)],
                         capture_output=True, text=True)
    assert got.returncode == 1, got.stdout + got.stderr  # every check SKIP: no motion check ran
    lines = got.stdout.rstrip().splitlines()
    assert lines[-1] == "arm_api: FAIL"
    assert lines[-2].startswith("no motion check ran"), lines[-2]
    assert [line.split()[:2] for line in lines[-15:-2]] == [["SKIP", i] for i in ARM_API_IDS]
    assert (ws / "conformance" / "ref_arm" / "arm_api" / "report.json").is_file()


@pytest.mark.parametrize("motion_status,fake_status,code,verdict", [
    ("SKIP", "PASS", 1, "arm_api: FAIL"),   # the fake run passed, but no motion check ran
    ("PASS", "SKIP", 0, "arm_api: PASS"),
    ("PASS", "PASS", 0, "arm_api: PASS"),
    ("PASS", "FAIL", 1, "arm_api: FAIL"),
])
def test_cli_verdict_needs_a_motion_check(tmp_path, monkeypatch, capsys, motion_status, fake_status, code, verdict):
    from dora_moveit.conformance import cli
    from dora_moveit.conformance.arm_api.checks import FAKE_IDS

    checks = [{"id": i, "status": "SKIP", "detail": "d"} for i in MOTION_IDS]
    checks[0]["status"] = motion_status  # one motion check that ran is enough
    checks += [{"id": i, "status": fake_status, "detail": "d"} for i in FAKE_IDS]
    monkeypatch.setattr(cli, "run_arm_api", lambda *a, **k: {"checks": checks})
    got = cli.main(["arm-api", "--package", "builtin:ref_arm", "--arm", "ref_arm",
                    "--workspace", str(tmp_path / "ws")])
    lines = capsys.readouterr().out.rstrip().splitlines()
    assert (got, lines[-1]) == (code, verdict)
    assert any(line.startswith("no motion check ran") for line in lines) == (motion_status == "SKIP")


def test_refused_while_latched_needs_a_latched_gate():
    app = _FakeApp()  # its gate is not latched
    try:
        desc = load_package(REF_ARM_PACKAGE).arm("ref_arm")
        client = ArmClient(app.port)
        run = suite._MotionRun(client, client, desc, commandable_chain(desc))
        got = suite._attempt("arm_api.refused_while_latched", run.refused_while_latched)
    finally:
        app.close()
    assert (got.status, got.detail) == ("FAIL", "not run: the gate is not latched")
    assert _commands(app.log) == []  # no motion was sent
