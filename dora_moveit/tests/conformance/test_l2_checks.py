"""L2 judging from hand-made records (no dora): the record format is the one ``arm_l2/app.py`` writes."""

import dataclasses
import json
import shutil
import sys
from pathlib import Path
from dora_moveit.conformance import REF_ARM_PACKAGE

import numpy as np
import pytest
import yaml

from dora_moveit.conformance.arm_l2.checks import L2_IDS, NOISE_MARGIN, judge_l2
from dora_moveit.conformance.arm_l2 import suite
from dora_moveit.conformance._dora_guard import GUARD_PATH
from dora_moveit.controller.messages import DEFAULTS
from dora_moveit.description.arm import load_arm_description

HERE = Path(__file__).resolve().parent
REF = REF_ARM_PACKAGE
DESC = load_arm_description(REF / "arms" / "ref_arm.arm.yaml")
HOME = [0.3, -0.4, 0.6, 0.0]
READY = [0.0, 0.5, -0.5, 1.0]
DT = 0.02


class Rec:
    """A record built along a timeline: ``still`` / ``move`` add arm_joint_state samples at 50 Hz."""

    def __init__(self, q0=HOME):
        self.t = 1000.0
        self.q = np.array(q0, dtype=float)
        self.events = [{"event": "start", "t": self.t, "chain": "main", "joints": ["j1", "j2", "j3", "j4"]}]

    def state(self):
        self.events.append({"event": "state", "t": round(self.t, 4), "q": {"main": self.q.tolist()}})

    def still(self, s, drift=0.0):
        n = int(round(s / DT))
        q0 = self.q.copy()
        for i in range(n):
            self.t += DT
            self.q = q0 + drift * (i + 1) / n
            self.state()

    def move(self, target, s):
        q0, target = self.q.copy(), np.array(target, dtype=float)
        n = int(round(s / DT))
        for i in range(n):
            self.t += DT
            self.q = q0 + (target - q0) * (i + 1) / n
            self.state()

    def add(self, **e):
        self.events.append(e)


def good_record(**faults):
    """What a good sim gives: boot still, reach every pose and an offset point, stop, estop, release, end."""
    r = Rec()
    r.state()
    t0 = r.t
    r.still(3.0)
    r.add(event="boot", t0=t0, t1=r.t)
    for label, target in (("pose:home", HOME), ("pose:ready", READY), ("offset", [0.5, 0.3, -0.2, 0.8])):
        g0 = r.t
        r.move(target, 1.0)
        if faults.get("miss") and label == "pose:ready":
            r.q = r.q + np.array([0.0, 0.3, 0.0, 0.0])
        g1 = r.t
        r.still(0.3)
        r.add(event="go", phase="reach", label=label, target=list(target), t0=g0, t1=g1, ok=True, t_settled=r.t)
    # stop: moving toward far, stop sent mid-way, confirmed 0.3 s later, then still
    g0 = r.t
    r.add(event="go", phase="stop", label="far", target=[1.0, 1.0, 0.5, 1.5], t0=g0, t1=g0, ok=True,
          t_settled=g0, wait=False)
    r.move([0.8, 0.8, 0.3, 1.3], 1.0)
    s0 = r.t
    r.move(r.q + 0.01, 0.2)
    r.still(0.1)
    s1 = r.t
    r.add(event="stop", t0=s0, t1=s1, ok=not faults.get("stop_false"), timeout=3.0)
    r.still(1.0, drift=faults.get("drift_after_stop", 0.0))
    # estop, then a go that must fail without motion
    r.add(event="estop", t=r.t, latched=True)
    r.still(0.3)
    e0 = r.t
    if faults.get("go_while_latched"):
        r.move([0.9, 0.9, 0.4, 1.4], 1.0)
    else:
        r.still(1.0)
    r.add(event="go", phase="estop", label="while latched", target=[0.9, 0.9, 0.4, 1.4], t0=e0, t1=r.t,
          ok=bool(faults.get("go_while_latched")), t_settled=r.t)
    r.still(0.3)
    # release, then a go that must succeed
    rl0 = r.t
    r.still(0.2)
    r.add(event="release", t0=rl0, t1=r.t, ok=True)
    g0 = r.t
    r.move([0.9, 0.9, 0.4, 1.4], 1.0)
    r.add(event="go", phase="release", label="after release", target=[0.9, 0.9, 0.4, 1.4], t0=g0, t1=r.t, ok=True,
          t_settled=r.t + 0.3)
    r.still(0.3)
    r.add(event="end", t=r.t)
    r.add(event="dataflow_exit", t=r.t + 1.5, exit_code=0, stopped="interrupt", tracebacks=0)
    return r.events


def by_id(checks):
    return {c.id: c for c in checks}


def test_good_record_passes_every_check():
    checks = judge_l2(good_record(), DESC, DEFAULTS)
    assert [c.id for c in checks] == list(L2_IDS)
    assert all(c.status == "PASS" for c in checks), [(c.id, c.status, c.detail) for c in checks]


def test_reach_fails_when_arm_never_arrives():
    got = by_id(judge_l2(good_record(miss=True), DESC, DEFAULTS))["L2.reach"]
    assert got.status == "FAIL"
    assert "pose:ready" in got.detail and "j2" in got.detail and "0.300" in got.detail


def test_reach_tolerance_follows_the_defaults():
    rec = good_record(miss=True)
    assert by_id(judge_l2(rec, DESC, dataclasses.replace(DEFAULTS, arrival_tolerance=0.35)))["L2.reach"].status \
        == "PASS"


def test_reach_fails_when_go_reports_failure():
    rec = good_record()
    next(e for e in rec if e["event"] == "go" and e["label"] == "pose:home")["ok"] = False
    got = by_id(judge_l2(rec, DESC, DEFAULTS))["L2.reach"]
    assert got.status == "FAIL" and "pose:home" in got.detail and "go() returned False" in got.detail


def test_estop_fails_when_go_succeeds_while_latched():
    got = by_id(judge_l2(good_record(go_while_latched=True), DESC, DEFAULTS))["L2.estop"]
    assert got.status == "FAIL"
    assert "go() succeeded" in got.detail and "moved" in got.detail


def test_stop_fails_when_not_confirmed():
    got = by_id(judge_l2(good_record(stop_false=True), DESC, DEFAULTS))["L2.stop"]
    assert got.status == "FAIL" and "not confirmed" in got.detail


def test_stop_fails_when_the_arm_moves_after_the_confirmation():
    got = by_id(judge_l2(good_record(drift_after_stop=0.05), DESC, DEFAULTS))["L2.stop"]
    assert got.status == "FAIL" and "after" in got.detail


def test_stop_needs_a_moving_arm():
    rec = good_record()
    stop = next(e for e in rec if e["event"] == "stop")
    for e in rec:  # freeze the arm around the stop
        if e["event"] == "state" and stop["t0"] - 0.5 <= e["t"] <= stop["t1"]:
            e["q"] = {"main": [0.8, 0.8, 0.3, 1.3]}
    got = by_id(judge_l2(rec, DESC, DEFAULTS))["L2.stop"]
    assert got.status == "FAIL" and "not moving" in got.detail


def _boot_record(drift):
    r = Rec()
    r.state()
    t0 = r.t
    r.still(3.0, drift=np.array([0.0, drift, 0.0, 0.0]))
    r.add(event="boot", t0=t0, t1=r.t)
    return r.events


def test_boot_still_uses_still_eps_plus_noise():
    eps = DEFAULTS.still_position_eps
    inside = by_id(judge_l2(_boot_record(eps + 0.5 * NOISE_MARGIN), DESC, DEFAULTS))["L2.boot_still"]
    assert inside.status == "PASS", inside.detail  # moved more than still_position_eps: the margin lets it pass
    outside = by_id(judge_l2(_boot_record(eps + 1.5 * NOISE_MARGIN), DESC, DEFAULTS))["L2.boot_still"]
    assert outside.status == "FAIL" and "j2" in outside.detail
    assert f"{eps + NOISE_MARGIN:.4f}" in outside.detail


def test_boot_still_needs_three_seconds():
    r = Rec()
    r.state()
    t0 = r.t
    r.still(1.0)
    r.add(event="boot", t0=t0, t1=r.t)
    got = by_id(judge_l2(r.events, DESC, DEFAULTS))["L2.boot_still"]
    assert got.status == "FAIL" and "covers" in got.detail


def test_missing_scenarios_fail_with_a_reason():
    checks = judge_l2(_boot_record(0.0), DESC, DEFAULTS)
    got = by_id(checks)
    assert got["L2.boot_still"].status == "PASS"
    for cid in L2_IDS[1:]:
        assert got[cid].status == "FAIL" and got[cid].detail, cid


def test_shutdown():
    rec = good_record()
    assert by_id(judge_l2(rec, DESC, DEFAULTS))["L2.shutdown"].status == "PASS"
    late = [dict(e, t=e["t"] + 60) if e["event"] == "dataflow_exit" else e for e in rec]
    got = by_id(judge_l2(late, DESC, DEFAULTS))["L2.shutdown"]
    assert got.status == "FAIL" and "61.5 s after the app ended (limit 10.0 s)" in got.detail
    crashed = [dict(e, exit_code=1) if e["event"] == "dataflow_exit" else e for e in rec]
    assert by_id(judge_l2(crashed, DESC, DEFAULTS))["L2.shutdown"].status == "FAIL"
    traceback = [dict(e, tracebacks=2) if e["event"] == "dataflow_exit" else e for e in rec]
    assert by_id(judge_l2(traceback, DESC, DEFAULTS))["L2.shutdown"].status == "FAIL"
    no_end = [e for e in rec if e["event"] != "end"]
    assert by_id(judge_l2(no_end, DESC, DEFAULTS))["L2.shutdown"].status == "FAIL"


def test_app_error_is_reported():
    rec = good_record() + [{"event": "error", "t": 2000.0, "message": "RuntimeError: boom"}]
    got = by_id(judge_l2(rec, DESC, DEFAULTS))["L2.shutdown"]
    assert got.status == "FAIL" and "boom" in got.detail


# ------------------------------------------------------------------------------------------------ suite (no dora)


def _copy_ref(tmp_path, edit):
    root = tmp_path / "pkg"
    shutil.copytree(REF, root, ignore=shutil.ignore_patterns("__pycache__"))
    p = root / "dora_moveit_package.yaml"
    data = yaml.safe_load(p.read_text())
    edit(data)
    p.write_text(yaml.safe_dump(data, sort_keys=False))
    return root


def test_all_skip_without_sim_adapter(tmp_path):
    def drop_sim(data):
        del data["provides"]["adapters"]["ref_sim"]
        del data["provides"]["flows"]["ref_sim"]

    pkg = _copy_ref(tmp_path, drop_sim)
    out = suite.run_l2([pkg], "ref_arm", tmp_path / "ws", tmp_path / "work", {})
    assert [c["id"] for c in out["checks"]] == list(L2_IDS)
    assert all(c["status"] == "SKIP" and "no sim adapter" in c["detail"] for c in out["checks"])
    assert not (tmp_path / "work" / "L2" / "dora.log").exists()


def test_all_skip_for_a_trajectory_mode_sim(tmp_path):
    def trajectory(data):
        data["provides"]["adapters"]["ref_sim"]["mode"] = "trajectory"

    pkg = _copy_ref(tmp_path, trajectory)
    out = suite.run_l2([pkg], "ref_arm", tmp_path / "ws", tmp_path / "work", {})
    assert all(c["status"] == "SKIP" and "trajectory" in c["detail"] for c in out["checks"])


def test_stand_in_replaces_the_sim_adapter(tmp_path):
    from dora_moveit.description.package import load_package

    stand_in = HERE / "fixtures" / "stand_ins" / "sim_frozen.py"
    r = suite.render_l2([load_package(REF)], "ref_arm", tmp_path / "ws", tmp_path / "work", {},
                        sim_override=stand_in)
    arm = next(n for n in r.dataflow["nodes"] if n["id"] == "arm")
    assert arm["args"].startswith(str(stand_in)) and arm["inputs"]["joint_setpoint"] == "arm_gate/joint_setpoint"
    assert r.record["adapter"]["name"] == "ref_sim"
    app = next(n for n in r.dataflow["nodes"] if n["id"] == "app")
    assert app["env"]["L2_RECORD"] == str((tmp_path / "work" / "L2" / "record.jsonl").resolve())


def test_selftest_l0_cases(tmp_path):
    from dora_moveit.conformance import selftest

    assert selftest.main(["--level", "0", "--work", str(tmp_path)]) == 0
    rep = json.loads((tmp_path / "selftest_report.json").read_text())
    assert len(rep["cases"]) == 11 and all(r["ok"] for r in rep["cases"])


# ------------------------------------------------------------------------------------------------ tolerances


def _sim_tolerances(data):
    data["provides"]["adapters"]["ref_sim"]["tolerances"] = {"arrival_tolerance": 0.5}


def test_adapter_tolerances_do_not_loosen_the_judge(tmp_path, monkeypatch):
    """The sim adapter's own tolerances reach the executor only; the judge uses the contract defaults + --set."""
    pkg = _copy_ref(tmp_path, _sim_tolerances)
    seen = {}

    def fake_run(dora, yml, record, log_path, denv, say=None):
        flow = yaml.safe_load(yml.read_text())
        seen["executor"] = next(n for n in flow["nodes"] if n["id"] == "trajectory_executor")["env"]
        record.write_text("".join(json.dumps(e) + "\n" for e in good_record(miss=True)))
        log_path.write_text("")
        return {"t": 1e10, "exit_code": 0, "stopped": "interrupt", "tracebacks": 0, "wall_s": 1.0}

    monkeypatch.setattr(suite, "find_dora", lambda env: "dora")
    monkeypatch.setattr(suite, "run_dataflow", fake_run)
    out = suite.run_l2([pkg], "ref_arm", tmp_path / "ws", tmp_path / "work", {})
    assert seen["executor"]["ARRIVAL_TOLERANCE"] == "0.5"
    assert out["defaults_overridden"] == {}
    reach = next(c for c in out["checks"] if c["id"] == "L2.reach")
    assert reach["status"] == "FAIL" and "limit 0.02" in reach["detail"]
    out = suite.run_l2([pkg], "ref_arm", tmp_path / "ws", tmp_path / "work", {"arrival_tolerance": 0.35})
    assert out["defaults_overridden"] == {"arrival_tolerance": 0.35}
    assert seen["executor"]["ARRIVAL_TOLERANCE"] == "0.35"
    assert next(c for c in out["checks"] if c["id"] == "L2.reach")["status"] == "PASS"


def test_set_stop_timeout_reaches_the_app(tmp_path):
    from dora_moveit.description.package import load_package

    def app_env(overrides):
        r = suite.render_l2([load_package(REF)], "ref_arm", tmp_path / "ws", tmp_path / "work", overrides)
        return next(n for n in r.dataflow["nodes"] if n["id"] == "app")["env"]

    assert float(app_env({})["L2_STOP_CONFIRM_TIMEOUT_S"]) == DEFAULTS.stop_confirm_timeout_s
    assert float(app_env({"stop_confirm_timeout_s": 4.0})["L2_STOP_CONFIRM_TIMEOUT_S"]) == 4.0


def test_l2_app_config_module_written_empty_by_the_renderer(tmp_path, monkeypatch):
    """The L2 app is a MoveGroup app: the renderer writes ROBOT_CONFIG_MODULE empty, whatever the shell exports."""
    from dora_moveit.description.package import load_package

    monkeypatch.setenv("ROBOT_CONFIG_MODULE", "some.robot.config")
    r = suite.render_l2([load_package(REF)], "ref_arm", tmp_path / "ws", tmp_path / "work", {})
    assert next(n for n in r.dataflow["nodes"] if n["id"] == "app")["env"]["ROBOT_CONFIG_MODULE"] == ""


def test_run_dataflow_starts_dora_under_the_guard(tmp_path, monkeypatch):
    seen = {}

    def fake_popen(*args, **kwargs):
        seen["args"], seen["kwargs"] = args, kwargs
        raise RuntimeError("stop")

    monkeypatch.setattr(suite.subprocess, "Popen", fake_popen)
    yml = tmp_path / "flow.yml"
    with pytest.raises(RuntimeError, match="stop"):
        suite.run_dataflow("dora", yml, tmp_path / "rec.jsonl", tmp_path / "dora.log", {})
    assert seen["args"][0] == [sys.executable, "-I", str(GUARD_PATH), "--", "dora", "run", str(yml)]
    assert seen["kwargs"]["start_new_session"] is True
