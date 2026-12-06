"""The arm_api suite without dora: rendering, adapter choice, ports, SKIPs, the paired request and the command line."""

import json
import shutil
import socket
import subprocess
import sys
import threading

import pytest
import yaml

from dora_moveit.conformance import REF_ARM_PACKAGE
from dora_moveit.conformance.arm_api import suite
from dora_moveit.conformance.arm_api.checks import ARM_API_IDS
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


def test_request_pair_without_a_reply_raises():
    silent = _silent()
    try:
        with pytest.raises(ArmApiError):
            suite.request_pair(silent.getsockname()[1], ("stop", {}), ("stop", {}), timeout=0.2)
    finally:
        silent.close()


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
    assert got.returncode == 0, got.stdout + got.stderr
    lines = got.stdout.rstrip().splitlines()
    assert lines[-1] == "arm_api: PASS"
    assert [line.split()[:2] for line in lines[-14:-1]] == [["SKIP", i] for i in ARM_API_IDS]
    assert (ws / "conformance" / "ref_arm" / "arm_api" / "report.json").is_file()
