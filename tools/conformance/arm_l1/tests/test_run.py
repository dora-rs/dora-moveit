import dataclasses
import json

import pytest

from arm_l1 import run
from arm_l1.run import UsageError, parse_overrides
from dora_moveit.controller.messages import DEFAULTS

REF_ARM = run.HERE / "ref_arm.arm.yaml"


def test_set_overrides_arrival_tolerance():
    d = parse_overrides(["arrival_tolerance=0.04"])
    assert d.arrival_tolerance == 0.04
    assert dataclasses.replace(d, arrival_tolerance=DEFAULTS.arrival_tolerance) == DEFAULTS


def test_no_overrides_is_defaults():
    assert parse_overrides([]) == DEFAULTS


def test_set_unknown_key_is_usage_error():
    with pytest.raises(UsageError) as e:
        parse_overrides(["bogus=1"])
    assert "arrival_tolerance" in str(e.value)


@pytest.mark.parametrize("v", ["arrival_tolerance=abc", "arrival_tolerance=-1", "arrival_tolerance=nan",
                               "arrival_tolerance=inf", "arrival_tolerance=0", "arrival_tolerance", "=1"])
def test_set_bad_value_is_usage_error(v):
    with pytest.raises(UsageError):
        parse_overrides([v])


def _stub(monkeypatch):
    monkeypatch.setattr(run, "find_dora", lambda env: "dora")
    monkeypatch.setattr(run, "run_scenario",
                        lambda dora, scn_dir, scenario, length, denv: {"exit_code": 0, "length_s": length,
                                                                       "wall_s": 0.0, "command": "stub"})
    seen = {}

    def fake_judge(mode, spec, lower, upper, d, work, scenarios, only):
        seen["d"] = d
        return [run.CheckResult("X.ok", "PASS", "")]

    monkeypatch.setattr(run, "judge", fake_judge)
    return seen


def test_report_records_overrides(tmp_path, monkeypatch):
    seen = _stub(monkeypatch)
    d = parse_overrides(["arrival_tolerance=0.04"])
    report = run.run_l1("x.py", "setpoint", REF_ARM, tmp_path, d=d, log=lambda s: None)
    assert seen["d"] == d
    assert report["defaults_overridden"] == {"arrival_tolerance": 0.04}
    assert report["level"] == "L1 PASS (overridden: arrival_tolerance=0.04)"
    assert json.loads((tmp_path / "report.json").read_text())["defaults_overridden"] == {"arrival_tolerance": 0.04}


def test_report_without_overrides(tmp_path, monkeypatch):
    _stub(monkeypatch)
    report = run.run_l1("x.py", "setpoint", REF_ARM, tmp_path, log=lambda s: None)
    assert report["defaults_overridden"] == {}
    assert report["level"] == "L1 PASS"


@pytest.mark.parametrize("status,code", [("FAIL", 1), ("PASS", 0)])
@pytest.mark.parametrize("extra", [[], ["--set", "arrival_tolerance=0.04"]])
def test_main_exit_code_follows_failed_with_and_without_override(tmp_path, monkeypatch, status, code, extra):
    _stub(monkeypatch)
    monkeypatch.setattr(run, "judge", lambda *a, **k: [run.CheckResult("X.c", status, "")])
    argv = ["--adapter", "x.py", "--mode", "setpoint", "--description", str(REF_ARM), "--work", str(tmp_path)] + extra
    assert run.main(argv) == code
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["failed"] is (status == "FAIL")
    assert ("overridden" in report["level"]) == bool(extra)
