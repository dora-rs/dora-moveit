import dataclasses
import json
import os
import signal
import sys
import threading
import time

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


# ---------------------------------------------------------------- Ctrl-C: the adapter gets its graceful stop

STUB_CHILD = r'''
import signal, sys, time
from pathlib import Path
log = Path(sys.argv[1])
mode = sys.argv[2]          # "graceful": exit 0.3 s after SIGINT; "stubborn": ignore SIGINT and SIGTERM
def note(what):
    with log.open("a") as f:
        f.write(what + "\n")
def on_int(signum, frame):
    note("INT")
    if mode == "graceful":
        time.sleep(0.3)
        note("exit")
        sys.exit(0)
signal.signal(signal.SIGINT, on_int)
signal.signal(signal.SIGTERM, lambda s, f: note("TERM"))
note("ready")
while True:
    time.sleep(0.05)
'''


def _stub_cmd(tmp_path, mode):
    script = tmp_path / "child.py"
    script.write_text(STUB_CHILD)
    return [sys.executable, str(script), str(tmp_path / "signals.txt"), mode]


def _ctrl_c_after_ready(tmp_path, times=1, gap=0.2):
    """What a terminal Ctrl-C does to this process: SIGINT, once the stub child has its handlers."""
    def fire():
        deadline = time.monotonic() + 10
        while "ready" not in _signals(tmp_path):
            if time.monotonic() > deadline:
                return  # the child never started: do not interrupt the test session
            time.sleep(0.02)
        for _ in range(times):
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(gap)
    th = threading.Thread(target=fire, daemon=True)
    th.start()
    return th


def _signals(tmp_path):
    p = tmp_path / "signals.txt"
    return p.read_text().split() if p.exists() else []


def test_interrupt_forwards_one_sigint_and_waits_for_a_graceful_exit(tmp_path):
    log = (tmp_path / "dora.log").open("w")
    _ctrl_c_after_ready(tmp_path)
    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        run.run_dora(_stub_cmd(tmp_path, "graceful"), tmp_path, dict(os.environ), log, grace_s=5.0, term_grace_s=1.0)
    assert _signals(tmp_path) == ["ready", "INT", "exit"]       # one SIGINT, no SIGTERM, not killed
    assert time.monotonic() - t0 < 4.0


def test_further_ctrl_c_during_the_wait_is_not_forwarded(tmp_path):
    log = (tmp_path / "dora.log").open("w")
    _ctrl_c_after_ready(tmp_path, times=3, gap=0.05)
    with pytest.raises(KeyboardInterrupt):
        run.run_dora(_stub_cmd(tmp_path, "graceful"), tmp_path, dict(os.environ), log, grace_s=5.0, term_grace_s=1.0)
    assert _signals(tmp_path) == ["ready", "INT", "exit"]


def test_interrupt_escalates_only_after_the_grace_time(tmp_path):
    log = (tmp_path / "dora.log").open("w")
    _ctrl_c_after_ready(tmp_path)
    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        run.run_dora(_stub_cmd(tmp_path, "stubborn"), tmp_path, dict(os.environ), log, grace_s=1.0, term_grace_s=0.5)
    elapsed = time.monotonic() - t0
    assert _signals(tmp_path) == ["ready", "INT", "TERM"]       # then SIGKILL (it ignores SIGTERM)
    assert elapsed >= 1.5


def test_child_runs_outside_the_terminal_process_group(tmp_path):
    # a terminal Ctrl-C reaches only run.py, which forwards exactly one SIGINT to dora run
    log = (tmp_path / "dora.log").open("w")
    cmd = [sys.executable, "-c", "import os; print(os.getpgid(0), os.getsid(0))"]
    assert run.run_dora(cmd, tmp_path, dict(os.environ), log) == 0
    log.close()
    pgid, sid = map(int, (tmp_path / "dora.log").read_text().split())
    assert pgid != os.getpgid(0)


def test_interrupted_run_writes_no_report_and_exits_130(tmp_path, monkeypatch, capsys):
    _stub(monkeypatch)
    (tmp_path / "report.json").write_text('{"level": "L1 PASS"}')   # a stale report from an earlier run
    calls = []

    def interrupted(dora, scn_dir, scenario, length, denv):
        calls.append(scenario)
        raise KeyboardInterrupt

    monkeypatch.setattr(run, "run_scenario", interrupted)
    code = run.main(["--adapter", "x.py", "--mode", "setpoint", "--description", str(REF_ARM),
                     "--work", str(tmp_path)])
    assert code == 130
    assert calls == ["boot"]                                       # no further scenario started
    assert not (tmp_path / "report.json").exists()
    out = capsys.readouterr()
    assert "PASS" not in out.out and "interrupted" in out.err
