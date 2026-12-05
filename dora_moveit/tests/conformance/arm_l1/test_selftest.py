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
