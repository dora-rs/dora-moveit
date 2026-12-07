"""The real selftest: dora dataflows against every good and bad reference stand-in (several minutes)."""

import subprocess

import pytest

from dora_moveit.conformance.arm_l1 import selftest
from dora_moveit.conformance.arm_l1.run import dora_env, find_dora


def _dora_1_1() -> bool:
    env = dora_env()
    dora = find_dora(env)
    if dora is None:
        return False
    try:
        out = subprocess.run([dora, "--version"], capture_output=True, text=True, env=env, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    parts = out.split()
    return len(parts) >= 2 and parts[-1].startswith("1.1.")


@pytest.mark.dora
@pytest.mark.skipif(not _dora_1_1(), reason="needs dora 1.1.x")
def test_selftest_catches_every_bad_stand_in(tmp_path):
    assert selftest.main(["--work", str(tmp_path)]) == 0


def _report(statuses, exit_code=0):
    return {"checks": [{"id": i, "status": s, "detail": d} for i, (s, d) in statuses.items()],
            "scenarios": {"boot": {"exit_code": exit_code}}}


def test_a_crashed_bad_stand_in_is_not_counted_as_caught(tmp_path):
    case = selftest.Case("boot_motion", "setpoint", "boot_motion", "A1.boot_still")
    (tmp_path / "boot").mkdir()
    for f in ("record.jsonl", "truth.jsonl"):
        (tmp_path / "boot" / f).write_text("{}\n")
    caught = _report({"A1.boot_still": ("FAIL", "moved 1.1 rad"), "A2.state_format": ("PASS", "")})
    assert selftest.judge_case(case, caught, tmp_path)["ok"]
    crashed = _report({"A1.boot_still": ("FAIL", "scenario boot: no record and no truth log"),
                       "A2.state_format": ("FAIL", "boot: no arm_joint_state received")}, exit_code=1)
    (tmp_path / "boot" / "truth.jsonl").unlink()
    row = selftest.judge_case(case, crashed, tmp_path)
    assert not row["ok"] and "not evidence" in row["got"]


def test_gripper_cases():
    by_name = {c.name: c for c in selftest.CASES}
    assert by_name["good_setpoint"].end_effector is False and by_name["good_setpoint"].env == ()
    assert by_name["good_setpoint_gripper"][1:] == ("setpoint", "", None, True, ())
    assert by_name["gripper_object"][1:] == ("setpoint", "", None, True, (("REF_GRIPPER_OBJECT", "0.4"),))
    assert by_name["gripper_opens_on_estop"].must_fail == "E2.estop_holds"
    assert by_name["gripper_accepts_out_of_range"].must_fail == "E3.malformed_refused"
    assert by_name["gripper_ignores_estop"][1:] == ("setpoint", "gripper_ignores_estop", "E2.estop_holds", True, ())
    assert all(by_name[n].end_effector
               for n in ("gripper_opens_on_estop", "gripper_accepts_out_of_range", "gripper_ignores_estop"))


def test_gripper_case_without_gripper_truth_is_not_evidence(tmp_path):
    case = selftest.Case("gripper_opens_on_estop", "setpoint", "gripper_opens_on_estop", "E2.estop_holds", True)
    (tmp_path / "ee_estop").mkdir()
    for f in ("record.jsonl", "truth.jsonl"):
        (tmp_path / "ee_estop" / f).write_text("{}\n")

    def report(detail):
        return {"checks": [{"id": "E2.estop_holds", "status": "FAIL", "detail": detail},
                           {"id": "A2.state_format", "status": "PASS", "detail": ""}],
                "scenarios": {"ee_estop": {"exit_code": 0}}}

    assert selftest.judge_case(case, report("the gripper opened after the estop"), tmp_path)["ok"]
    row = selftest.judge_case(case, report("scenario ee_estop: no truth log (see dora.log)"), tmp_path)
    assert not row["ok"] and "not evidence" in row["got"]


def test_stamp_cases_must_fail_a9_and_are_judged_on_the_stop_scenario(tmp_path):
    by_name = {c.name: c for c in selftest.CASES}
    for n in ("stamp_seq_skip", "stamp_backwards", "stamp_wall_clock", "stamp_unstamped_stop", "stamp_stop_at_read"):
        assert by_name[n][1:] == ("setpoint", n, "A9.source_stamps", False, ())
    case = by_name["stamp_seq_skip"]
    report = {"checks": [{"id": "A9.source_stamps", "status": "FAIL", "detail": "x"},
                         {"id": "A2.state_format", "status": "PASS", "detail": ""}],
              "scenarios": {"stop": {"exit_code": 0}}}
    (tmp_path / "stop").mkdir()
    for f in ("record.jsonl", "truth.jsonl"):
        (tmp_path / "stop" / f).write_text("{}\n")
    assert selftest.judge_case(case, report, tmp_path)["ok"]


def test_the_selftest_runs_its_stand_ins_with_a_lossless_probe(tmp_path, monkeypatch):
    seen = []

    def fake(*a, **kw):
        seen.append(kw.get("lossless_probe"))
        raise selftest.UsageError("stop here")

    monkeypatch.setattr(selftest, "run_l1", fake)
    assert selftest.main(["--work", str(tmp_path), "--case", "good_setpoint"]) == 2
    assert seen == [True]
