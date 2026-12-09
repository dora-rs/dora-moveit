"""The arm-exec/2 conformance suite (``dora-moveit-check arm-exec``): the step list in the Design order, the reply
check against the packaged schema, the client and the keeper on a loopback stand-in, the flow and the config file it
renders, the command line; and one dora run of the whole suite on the reference arm with its fake gripper.

The TTLs used here are synthetic test values, not recommendations.
"""

import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time

import pytest
import yaml

from dora_moveit.arm_exec import SCHEMA_PATH
from dora_moveit.arm_exec.codec import canonical, load_schema, parse_strict
from dora_moveit.arm_exec.config import KEYS, load_arm_exec_config
from dora_moveit.arm_exec.server import GENERIC_REPLY
from dora_moveit.conformance import REF_ARM_PACKAGE
from dora_moveit.conformance import cli
from dora_moveit.conformance.arm_exec import checks, suite
from dora_moveit.conformance.arm_exec.checks import STEP_IDS, STEPS, ReplyError, check_reply

from ..test_l2_dora import needs_dora

SCHEMA = load_schema(SCHEMA_PATH)
HEALTH_TTL_NS = 1_000_000_000  # synthetic
LEASE_TTL_NS = 2_000_000_000  # synthetic
BINDING = {"robot_id": "conformance.ref_arm", "boot_id": "boot-1", "backend_instance": "inst-1",
           "resources": ["arm", "gripper"]}


def test_steps_are_in_the_design_order():
    """Steps 1 to 12 of the Design, with B20's two deadline steps right after the lease lapse (9a, 9b) and the
    settle stop step right after the retire (7a): 15 steps."""
    assert [n for n, _ in STEPS] == ["1", "2", "3", "4", "5", "6", "7", "7a", "8", "9", "9a", "9b", "10", "11",
                                     "12"]
    assert STEP_IDS == ("arm_exec.describe", "arm_exec.revoke_evidence", "arm_exec.rearm_health",
                        "arm_exec.plan_only", "arm_exec.move_measured", "arm_exec.gripper", "arm_exec.retire",
                        "arm_exec.settle_after_success", "arm_exec.cancel", "arm_exec.lease_lapse", "arm_exec.deadline_budget",
                        "arm_exec.deadline_past", "arm_exec.health_lapse", "arm_exec.operator_motion",
                        "arm_exec.operator_estop")


# ------------------------------------------------------------------ the reply check

def _reply(rid, value=None, error=None):
    if error is not None:
        return canonical({"v": "arm-exec/2", "id": rid, "ok": False, "value": None, "error": error}).encode()
    return canonical({"v": "arm-exec/2", "id": rid, "ok": True, "value": value}).encode()


def test_check_reply_validates_the_envelope_and_the_value_kind():
    assert check_reply(SCHEMA, "health", _reply("q-1", {}), "q-1") == {"v": "arm-exec/2", "id": "q-1", "ok": True,
                                                                         "value": {}}
    err = check_reply(SCHEMA, "dispatch", _reply("q-2", error={"code": "REFUSED", "detail": "LATCHED"}), "q-2")
    assert err["error"] == {"code": "REFUSED", "detail": "LATCHED"}
    with pytest.raises(ReplyError, match="Describe"):  # an ok reply whose value is not the op's kind
        check_reply(SCHEMA, "describe", _reply("q-3", {}), "q-3")
    with pytest.raises(ReplyError, match="ArmReply"):  # a detail the schema does not list
        check_reply(SCHEMA, "dispatch", _reply("q-4", error={"code": "REFUSED", "detail": "SOMETHING"}), "q-4")
    with pytest.raises(ReplyError, match="id"):
        check_reply(SCHEMA, "health", _reply("q-5", {}), "q-6")
    with pytest.raises(ReplyError, match="JSON"):
        check_reply(SCHEMA, "health", b'{"v": "arm-exec/2", "v": 1}', "q-7")
    with pytest.raises(ReplyError, match="BAD_REQUEST"):  # the generic reply is never expected by default
        check_reply(SCHEMA, "health", GENERIC_REPLY, "q-8")
    assert check_reply(SCHEMA, "describe", GENERIC_REPLY, "q-9", generic=True)["id"] == "invalid"


def test_check_reply_validates_fence_acks_by_variant():
    request = {"binding": BINDING, "simulated": True, "operation_id": "rv-1", "control_epoch": "1",
               "kind": "revoke", "stop_revision": "1"}
    ack = {"request": request, "receipt": {"robot_id": BINDING["robot_id"], "backend_instance": "inst-1",
                                           "control_epoch": "1", "resources": ["arm", "gripper"], "revoked": True},
           "fence_seq": "1", "applied_fence_seq": "1", "ack_at_ns": "5"}
    assert check_reply(SCHEMA, "revoke", _reply("q-1", ack), "q-1")["value"] == ack
    with pytest.raises(ReplyError, match="FenceAckRetire"):  # a revoke receipt never stands in for a retire one
        check_reply(SCHEMA, "retire", _reply("q-2", ack), "q-2")


# ------------------------------------------------------------------ config, render

def test_exec_config_round_trips_through_the_node_loader(tmp_path):
    config = checks.exec_config(19990, "t" * 32, "ref_arm", ["arm", "gripper"], HEALTH_TTL_NS, LEASE_TTL_NS)
    assert set(config) == set(KEYS)
    assert (config["health_max_ttl_ns"], config["lease_max_ttl_ns"]) == ("1000000000", "2000000000")
    assert config["robot_id"] == "conformance.ref_arm" and config["simulated"] is True
    path = suite.write_exec_config(tmp_path / "arm_exec_config.json", config)
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    loaded = load_arm_exec_config(path, 19988, None, ["arm", "gripper"])
    assert (loaded.port, loaded.health_max_ttl_ns, loaded.lease_max_ttl_ns) == (19990, HEALTH_TTL_NS, LEASE_TTL_NS)
    assert checks.robot_id_for("my arm/1") == "conformance.my_arm_1"


def test_render_arm_exec_flow(tmp_path):
    cfg = tmp_path / "arm_exec_config.json"
    rendered = suite.render_arm_exec([REF_ARM_PACKAGE], "ref_fake", tmp_path / "ws", 4001, cfg, "arm_exec_ref_arm")
    app = next(n for n in rendered.dataflow["nodes"] if n["id"] == "app")
    assert app["args"] == "-m dora_moveit.nodes.arm_command"
    env = app["env"]
    assert (env["ARM_API_OPERATOR_PORT"], env["ARM_API_APP_PORT"]) == ("4001", "off")
    assert env["ARM_EXEC_CONFIG"] == str(cfg) and env["DORA_MOVEIT_END_EFFECTOR"] == "gripper"
    assert "arm_status" in app["inputs"]


# ------------------------------------------------------------------ step 7 without dora

def test_step_7_retires_its_own_plan_only_move_whatever_step_4_left(monkeypatch):
    """Step 7 does not lean on step 4 (which fails on an arm whose named poses are all where it starts): it plans the
    far move without executing it, retires that, and expects NO_FENCE_STOP."""
    calls = []
    run = object.__new__(suite._Run)
    run.binding, run.epoch, run.fence_seq, run.lease_ttl_ns = BINDING, 2, 1, LEASE_TTL_NS
    run._numbers = iter(range(1, 100))
    run.idle = run.require_armed = lambda: None
    run._far_motion = lambda plan_only=False, **kw: (
        {"kind": "arm_joints", "positions": {"j1": 1.0}, "plan_only": plan_only, "budget_ns": "30000000000",
         "valid_until": None}, [1.0])
    run.renew = lambda *args, **kw: None
    run.k = type("K", (), {"forget": lambda self, mid: None})()
    run.wait_final = lambda mid, **kw: ({"motion_id": mid, "phase": "SUCCEEDED", "reason": "", "executed": False,
                                         "plan_only": True}, 0)
    run.describe = lambda: {"latched": False, "control_epoch": "2"}

    def ok(op, params, what=""):
        calls.append((op, params))
        if op == "dispatch":
            return {}
        assert op == "retire"
        return {"request": params, "receipt": {"resource": "arm"}, "fence_seq": "2"}

    def err(op, params, code, detail=None, what=""):
        calls.append((op, params, code, detail))
        return {"code": code, "detail": detail}
    run.ok, run.err = ok, err
    detail = run.s7_retire()
    dispatch = calls[0][1]
    assert calls[0][0] == "dispatch" and dispatch["motion"]["plan_only"] is True
    assert [c[0] for c in calls[1:3]] == ["retire", "retire"] and calls[1][1]["motion_id"] == dispatch["motion_id"]
    assert calls[3][0] == "evidence" and calls[3][2:] == ("BACKEND_UNCONFIRMED", "NO_FENCE_STOP")
    assert "plan only" in detail and run.fence_seq == 2


# ------------------------------------------------------------------ step 9a without dora

class _Step9a:
    """Step 9a's logic on stubs: a fake ``now_ns`` clock, a probe that plans for ``planning_ns`` and a budget motion
    whose final record is ``ABORTED`` ``deadline`` with ``executed`` as given."""

    def __init__(self, monkeypatch, executed, planning_ns=400_000_000, duration_s=3.0):
        self.clock = 1_000 * suite.NS
        self.dispatched = []
        monkeypatch.setattr(suite, "_now_ns", lambda: self.clock)
        run = object.__new__(suite._Run)
        run.binding, run.epoch, run.lease_ttl_ns = BINDING, 2, LEASE_TTL_NS
        run._numbers = iter(range(1, 100))
        run.idle = run.require_armed = lambda: None
        run._far_motion = lambda plan_only=False, **kw: (
            {"kind": "arm_joints", "positions": {"j1": 1.0}, "plan_only": plan_only, "budget_ns": "30000000000"},
            [1.0])
        run.renew = lambda *args: None
        run._watch_stopped = lambda motion_id, rec, target: "still"
        run.k = self
        run.ok = self.ok
        run.wait_final = self.wait_final
        self.run, self.executed, self.planning_ns, self.duration_s = run, executed, planning_ns, duration_s

    def ok(self, op, params, what=""):
        assert op == "dispatch"
        SCHEMA.validate("DispatchParams", params)
        self.dispatched.append((self.clock, params))
        return {}

    def wait_final(self, motion_id):
        sent, params = self.dispatched[-1]
        if params["motion"]["plan_only"]:
            self.clock = sent + self.planning_ns
            return {"phase": "SUCCEEDED", "plan": {"duration_s": self.duration_s}, "executed": False}, self.clock
        self.clock = sent + int(params["motion"]["budget_ns"]) + 100_000_000
        return {"motion_id": motion_id, "phase": "ABORTED", "reason": "deadline", "executed": self.executed}, \
            self.clock

    def forget(self, motion_id):
        pass

    def renewed(self, motion_id):
        sent, params = self.dispatched[-1]
        return [(2, sent + int(params["motion"]["budget_ns"]) + int(params["lease"]["valid_until_ns"]))]


def test_step_9a_needs_the_move_executing_when_the_deadline_cuts_it(monkeypatch):
    """A deadline that cut the motion while it was still planning proves nothing about stopping a running move."""
    with pytest.raises(suite._Fail, match="executed"):
        _Step9a(monkeypatch, executed=False).run.s9a_deadline_budget()
    assert "ABORTED deadline" in _Step9a(monkeypatch, executed=True).run.s9a_deadline_budget()


def test_step_9a_budget_has_the_probes_planning_time_as_headroom(monkeypatch):
    """The budget is the probe's planning time plus a third of the planned duration, so on a slow planner the cut
    still comes while the move executes."""
    step = _Step9a(monkeypatch, executed=True, planning_ns=900_000_000, duration_s=3.0)
    step.run.s9a_deadline_budget()
    budget = int(step.dispatched[-1][1]["motion"]["budget_ns"])
    assert budget >= 900_000_000 + 1_000_000_000
    assert budget < 900_000_000 + 3_000_000_000  # still before the move would end


def _copy_ref(tmp_path, edit):
    root = tmp_path / "pkg"
    shutil.copytree(REF_ARM_PACKAGE, root, ignore=shutil.ignore_patterns("__pycache__"))
    p = root / "dora_moveit_package.yaml"
    data = yaml.safe_load(p.read_text())
    edit(data["provides"])
    p.write_text(yaml.safe_dump(data, sort_keys=False))
    return root


def test_every_step_skips_without_a_fake_adapter(tmp_path, monkeypatch):
    def no_fake(p):
        p["adapters"].pop("ref_fake")
        p["flows"].pop("ref_fake")

    def never(*args, **kwargs):
        raise AssertionError("no dataflow may start")

    monkeypatch.setattr(suite, "find_dora", never)
    monkeypatch.setattr(suite, "start_dataflow", never)
    out = suite.run_arm_exec([_copy_ref(tmp_path, no_fake)], "ref_arm", tmp_path / "ws", tmp_path / "work",
                             None, None, HEALTH_TTL_NS, LEASE_TTL_NS, log=lambda s: None)
    assert [c["id"] for c in out["checks"]] == list(STEP_IDS)
    assert all(c["status"] == "SKIP" and "fake" in c["detail"] for c in out["checks"]), out["checks"]
    rep = json.loads((tmp_path / "work" / "arm_exec" / "report.json").read_text())
    assert rep["checks"] == out["checks"] and rep["runs"] == []


# ------------------------------------------------------------------ the client and the keeper

class StandIn:
    """A loopback UDP server thread: every request is checked against ``ArmRequest`` and kept in ``requests``;
    ``answer(request)`` gives the reply bytes (None: no reply)."""

    def __init__(self, answer):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.settimeout(0.05)
        self.port = self.sock.getsockname()[1]
        self.answer = answer
        self.requests = []
        self.faults = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                data, sender = self.sock.recvfrom(65535)
            except socket.timeout:
                continue
            try:
                req = parse_strict(data)
                SCHEMA.validate("ArmRequest", req)
            except Exception as exc:  # noqa: BLE001
                self.faults.append(f"{type(exc).__name__}: {exc}")
                continue
            self.requests.append(req)
            for out in self.answer(req) or []:
                self.sock.sendto(out, sender)

    def close(self):
        self._stop.set()
        self._thread.join(2.0)
        self.sock.close()


def test_client_skips_other_ids_and_validates_each_reply():
    def answer(req):
        return [_reply("someone-else", {}), _reply(req["id"], {})]

    stand_in = StandIn(answer)
    client = suite.ExecClient(stand_in.port, "t" * 32, SCHEMA, timeout=1.0)
    try:
        assert client.request("health", {"binding": BINDING, "simulated": True, "sequence": "1",
                                         "issued_at_ns": "1", "valid_until_ns": "2"})["ok"] is True
        assert stand_in.requests[0]["token"] == "t" * 32 and stand_in.faults == []
    finally:
        client.close()
        stand_in.close()


def test_client_without_a_reply_raises():
    stand_in = StandIn(lambda req: None)
    client = suite.ExecClient(stand_in.port, "t" * 32, SCHEMA, timeout=0.2)
    try:
        with pytest.raises(suite.ExecError, match="no reply to describe"):
            client.request("describe", {})
    finally:
        client.close()
        stand_in.close()


def test_client_refuses_a_schema_invalid_reply():
    stand_in = StandIn(lambda req: [_reply(req["id"], {"not": "a describe value"})])
    client = suite.ExecClient(stand_in.port, "t" * 32, SCHEMA, timeout=0.5)
    try:
        with pytest.raises(ReplyError, match="Describe"):
            client.request("describe", {})
    finally:
        client.close()
        stand_in.close()


def test_keeper_pulses_health_and_renews_in_sequence_until_the_motion_ends():
    ended = threading.Event()

    def answer(req):
        if req["op"] == "renew" and ended.is_set():
            return [_reply(req["id"], error={"code": "NOT_ACTIVE"})]
        return [_reply(req["id"], {})]

    stand_in = StandIn(answer)
    keeper = suite.Keeper(stand_in.port, "t" * 32, SCHEMA, HEALTH_TTL_NS // 10, period_s=0.01)
    keeper.start()
    try:
        keeper.health_on(BINDING, simulated=True)
        keeper.renew("m-1", "task-1", BINDING, "2", ttl_ns=200_000_000, period_s=0.03)
        time.sleep(0.4)
        ended.set()
        time.sleep(0.2)
        last = keeper.health_off()
        time.sleep(0.1)
        n_health = sum(1 for r in stand_in.requests if r["op"] == "health")
        time.sleep(0.2)
        assert sum(1 for r in stand_in.requests if r["op"] == "health") == n_health  # off means off
    finally:
        keeper.close()
        stand_in.close()
    pulses = [r["params"] for r in stand_in.requests if r["op"] == "health"]
    renews = [r["params"] for r in stand_in.requests if r["op"] == "renew"]
    assert len(pulses) >= 5 and [int(p["sequence"]) for p in pulses] == list(range(1, len(pulses) + 1))
    for p in pulses:
        assert int(p["valid_until_ns"]) - int(p["issued_at_ns"]) == HEALTH_TTL_NS // 10
    assert last == max(int(p["valid_until_ns"]) for p in pulses)
    assert len(renews) >= 5 and [int(p["sequence"]) for p in renews] == list(range(2, len(renews) + 2))
    assert {(p["motion_id"], p["task_id"], p["control_epoch"]) for p in renews} == {("m-1", "task-1", "2")}
    accepted = [seq for seq, _ in keeper.renewed("m-1")]  # the NOT_ACTIVE ones are not counted, and end it
    assert accepted == list(range(2, 2 + len(accepted))) and 0 < len(accepted) < len(renews)
    assert keeper.faults() == [] and stand_in.faults == []


def test_keeper_reports_a_refused_pulse_as_a_fault():
    stand_in = StandIn(lambda req: [_reply(req["id"], error={"code": "REFUSED", "detail": "HEALTH"})])
    keeper = suite.Keeper(stand_in.port, "t" * 32, SCHEMA, HEALTH_TTL_NS, period_s=0.01)
    keeper.start()
    try:
        keeper.health_on(BINDING, simulated=True)
        time.sleep(0.3)
        keeper.health_off()
    finally:
        keeper.close()
        stand_in.close()
    assert keeper.faults() and "REFUSED HEALTH" in keeper.faults()[0]


# ------------------------------------------------------------------ the command line

ARGS = ["arm-exec", "--package", "builtin:ref_arm", "--arm", "ref_arm", "--workspace"]


@pytest.mark.parametrize("extra,why", [
    (["--lease-ttl-ns", "2000000000"], "--health-ttl-ns"),
    (["--health-ttl-ns", "1000000000"], "--lease-ttl-ns"),
])
def test_cli_requires_both_ttls(tmp_path, monkeypatch, capsys, extra, why):
    monkeypatch.setattr(suite, "run_arm_exec", lambda *a, **k: pytest.fail("must not run"))
    with pytest.raises(SystemExit) as exc:
        cli.main(ARGS + [str(tmp_path)] + extra)
    assert exc.value.code == 2 and why in capsys.readouterr().err


@pytest.mark.parametrize("extra,why", [
    (["--health-ttl-ns", "1e9", "--lease-ttl-ns", "2000000000"], "--health-ttl-ns"),
    (["--health-ttl-ns", "1000000000", "--lease-ttl-ns", "-5"], "--lease-ttl-ns"),
    (["--health-ttl-ns", "1000000", "--lease-ttl-ns", "2000000000"], "at least"),
    (["--health-ttl-ns", "1000000000", "--lease-ttl-ns", "2000000000", "--port", "19990", "--operator-port",
      "19990"], "differ"),
    (["--health-ttl-ns", "1000000000", "--lease-ttl-ns", "2000000000", "--port", "70000"], "--port"),
])
def test_cli_usage_errors(tmp_path, monkeypatch, capsys, extra, why):
    monkeypatch.setattr(suite, "run_arm_exec", lambda *a, **k: pytest.fail("must not run"))
    monkeypatch.setattr(cli, "run_arm_exec", lambda *a, **k: pytest.fail("must not run"))
    code = cli.main(ARGS + [str(tmp_path)] + extra)
    assert code == 2 and why in capsys.readouterr().err


def test_cli_prints_each_step_and_the_verdict(tmp_path, monkeypatch, capsys):
    got = {}

    def fake_run(packages, arm, workspace, work, port, operator_port, health_ttl_ns, lease_ttl_ns, log):
        got.update(port=port, operator_port=operator_port, health=health_ttl_ns, lease=lease_ttl_ns)
        return {"checks": [{"id": i, "status": "PASS", "detail": "ok"} for i in STEP_IDS]}

    monkeypatch.setattr(cli, "run_arm_exec", fake_run)
    code = cli.main(ARGS + [str(tmp_path), "--health-ttl-ns", "1000000000", "--lease-ttl-ns", "2000000000",
                            "--port", "19990", "--operator-port", "19988"])
    out = capsys.readouterr().out
    assert code == 0 and out.rstrip().endswith("arm_exec: PASS")
    assert [line.split()[1] for line in out.splitlines() if line.startswith("PASS ")] == list(STEP_IDS)
    assert got == {"port": 19990, "operator_port": 19988, "health": HEALTH_TTL_NS, "lease": LEASE_TTL_NS}

    def failing(*a, **k):
        return {"checks": [{"id": i, "status": "FAIL" if i == "arm_exec.cancel" else "PASS", "detail": "x"}
                           for i in STEP_IDS]}

    monkeypatch.setattr(cli, "run_arm_exec", failing)
    assert cli.main(ARGS + [str(tmp_path), "--health-ttl-ns", "1000000000", "--lease-ttl-ns", "2000000000"]) == 1
    assert capsys.readouterr().out.rstrip().endswith("arm_exec: FAIL")


# ------------------------------------------------------------------ for real

@pytest.mark.dora
@needs_dora
def test_reference_arm_passes_arm_exec(tmp_path):
    ws = tmp_path / "ws"
    out = subprocess.run([sys.executable, "-m", "dora_moveit.conformance.cli", "arm-exec", "--package",
                          "builtin:ref_arm", "--arm", "ref_arm", "--workspace", str(ws),
                          "--health-ttl-ns", str(HEALTH_TTL_NS), "--lease-ttl-ns", str(LEASE_TTL_NS)],
                         capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.rstrip().endswith("arm_exec: PASS")
    rep = json.loads((ws / "conformance" / "ref_arm" / "arm_exec" / "report.json").read_text())
    assert [c["id"] for c in rep["checks"]] == list(STEP_IDS)
    assert all(c["status"] == "PASS" for c in rep["checks"]), rep["checks"]
    assert rep["runs"][0]["exit_code"] == 0 and rep["runs"][0]["tracebacks"] == 0
    assert set(rep["config"]) == set(KEYS) - {"token"}  # the token is never in the report
    assert not (ws / "conformance" / "ref_arm" / "arm_exec" / "arm_exec_config.json").exists()
