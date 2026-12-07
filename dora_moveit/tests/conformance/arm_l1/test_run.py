import dataclasses
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import yaml

from dora_moveit.conformance.arm_l1 import probe, run
from dora_moveit.conformance.arm_l1.run import UsageError, parse_overrides
from dora_moveit.conformance import REF_ARM_PACKAGE
from dora_moveit.controller.messages import DEFAULTS, ContractDefaults

from ..signal_stub import signals as _signals, stub_cmd as _stub_cmd

REF_ARM = REF_ARM_PACKAGE / "arms" / "ref_arm.arm.yaml"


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

    def fake_judge(mode, spec, lower, upper, d, work, scenarios, only, end_effector=None):
        seen["d"] = d
        seen["end_effector"] = end_effector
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

def _ctrl_c_after_ready(tmp_path, times=1, gap=0.2, sig=signal.SIGINT):
    """What a terminal Ctrl-C does to this process: SIGINT (or ``sig``), once the stub child has its handlers."""
    def fire():
        deadline = time.monotonic() + 10
        while "ready" not in _signals(tmp_path):
            if time.monotonic() > deadline:
                return  # the child never started: do not interrupt the test session
            time.sleep(0.02)
        for _ in range(times):
            os.kill(os.getpid(), sig)
            time.sleep(gap)
    th = threading.Thread(target=fire, daemon=True)
    th.start()
    return th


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
    # a terminal Ctrl-C reaches only the runner, which forwards exactly one SIGINT to dora run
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


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP])
def test_sigterm_and_sighup_take_the_graceful_path(tmp_path, sig):
    # a closed terminal (SIGHUP) or a plain kill (SIGTERM) must stop the arm like Ctrl-C does
    before = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    log = (tmp_path / "dora.log").open("w")
    th = _ctrl_c_after_ready(tmp_path, sig=sig)
    with pytest.raises(KeyboardInterrupt):
        run.run_dora(_stub_cmd(tmp_path, "graceful"), tmp_path, dict(os.environ), log, grace_s=5.0, term_grace_s=1.0)
    th.join()
    assert _signals(tmp_path) == ["ready", "INT", "exit"]
    assert {s: signal.getsignal(s) for s in before} == before    # handlers restored afterwards


def test_signals_are_ignored_from_the_interrupt_on(tmp_path, monkeypatch):
    # a fast second Ctrl-C must not escape between catching the first one and entering the wait
    seen = []
    monkeypatch.setattr(run, "_say", lambda text: seen.append(
        (text, [signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)])))
    log = (tmp_path / "dora.log").open("w")
    _ctrl_c_after_ready(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        run.run_dora(_stub_cmd(tmp_path, "graceful"), tmp_path, dict(os.environ), log, grace_s=5.0, term_grace_s=1.0)
    assert seen and all(h == [signal.SIG_IGN] * 3 for _, h in seen)
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_rapid_ctrl_c_presses_do_not_escape(tmp_path):
    log = (tmp_path / "dora.log").open("w")
    th = _ctrl_c_after_ready(tmp_path, times=20, gap=0.0)
    with pytest.raises(KeyboardInterrupt):
        run.run_dora(_stub_cmd(tmp_path, "graceful"), tmp_path, dict(os.environ), log, grace_s=5.0, term_grace_s=1.0)
    th.join()
    assert _signals(tmp_path) == ["ready", "INT", "exit"]


WRAPPER = r'''
import os, sys
sys.path.insert(0, sys.argv[1])
from dora_moveit.conformance.arm_l1 import run
with open(sys.argv[2], "w") as log:
    run.run_dora(sys.argv[3:], os.getcwd(), dict(os.environ), log)
'''

THREADED_WRAPPER = WRAPPER.replace(
    "import os, sys\n",
    "import os, sys, threading, time\n"
    "for _ in range(4):\n"
    "    threading.Thread(target=time.sleep, args=(60,), daemon=True).start()\n", 1)
assert "threading.Thread" in THREADED_WRAPPER


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_run_dora_runs_the_command_under_the_guard(tmp_path):
    code = ("import os; p = os.getppid(); print(p); "
            "print(open(f'/proc/{p}/cmdline', 'rb').read().replace(b'\\0', b' ').decode())")
    log_path = tmp_path / "dora.log"
    with log_path.open("w") as log:
        rc = run.run_dora([sys.executable, "-c", code], tmp_path, dict(os.environ), log)
    assert rc == 0
    lines = log_path.read_text().splitlines()
    assert int(lines[0]) != os.getpid()
    assert "_dora_guard.py" in lines[1]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_PDEATHSIG is Linux only")
def test_dora_run_gets_sigint_when_a_threaded_runner_is_killed(tmp_path):
    # Regression guard: it also passes without the guard on machines where the kernel race (a pdeath signal per
    # reparenting through a dying sibling thread) does not trigger.
    wrapper = tmp_path / "wrapper.py"
    wrapper.write_text(THREADED_WRAPPER)
    parent = subprocess.Popen([sys.executable, str(wrapper), str(Path(run.__file__).resolve().parents[3]),
                              str(tmp_path / "dora.log")]
                              + _stub_cmd(tmp_path, "graceful"), cwd=tmp_path)
    deadline = time.monotonic() + 10
    while "ready" not in _signals(tmp_path) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert "ready" in _signals(tmp_path)
    parent.kill()
    parent.wait()
    deadline = time.monotonic() + 5
    while "exit" not in _signals(tmp_path) and time.monotonic() < deadline:
        time.sleep(0.02)
    time.sleep(0.3)                                              # room for a second SIGINT to show up
    assert _signals(tmp_path) == ["ready", "INT", "exit"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_PDEATHSIG is Linux only")
def test_dora_run_gets_sigint_when_the_runner_is_killed(tmp_path):
    wrapper = tmp_path / "wrapper.py"
    wrapper.write_text(WRAPPER)
    parent = subprocess.Popen([sys.executable, str(wrapper), str(Path(run.__file__).resolve().parents[3]),
                              str(tmp_path / "dora.log")]
                              + _stub_cmd(tmp_path, "graceful"), cwd=tmp_path)
    deadline = time.monotonic() + 10
    while "ready" not in _signals(tmp_path) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert "ready" in _signals(tmp_path)
    parent.kill()                                                # SIGKILL: no handler of the runner runs
    parent.wait()
    deadline = time.monotonic() + 5
    while "exit" not in _signals(tmp_path) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert _signals(tmp_path) == ["ready", "INT", "exit"]


# ---------------------------------------------------------------- --confirm-each (a person at a real arm)

class _Stdin(io.StringIO):
    def __init__(self, text, tty=True):
        super().__init__(text)
        self.tty = tty
        self.reads = 0

    def isatty(self):
        return self.tty

    def readline(self, *a):
        self.reads += 1
        return super().readline(*a)


def _record_scenarios(monkeypatch):
    _stub(monkeypatch)
    ran = []

    def fake(dora, scn_dir, scenario, length, denv):
        ran.append(scenario)
        return {"exit_code": 0, "length_s": length, "wall_s": 0.0, "command": "stub"}

    monkeypatch.setattr(run, "run_scenario", fake)
    return ran


ARGS = ["--adapter", "x.py", "--mode", "setpoint", "--description", str(REF_ARM)]


def test_confirm_each_prompts_before_every_scenario(tmp_path, monkeypatch, capsys):
    ran = _record_scenarios(monkeypatch)
    stdin = _Stdin("\n" * 20)
    monkeypatch.setattr(sys, "stdin", stdin)
    assert run.main(ARGS + ["--work", str(tmp_path), "--confirm-each"]) == 0
    setpoint = list(run.MODE_SCENARIOS["setpoint"])
    assert ran == setpoint and stdin.reads == len(setpoint)
    err = capsys.readouterr().err
    for i, s in enumerate(setpoint):
        assert f"[{i + 1}/{len(setpoint)}] {s}:" in err
    assert "Streams a step target for 0.3 s" in err    # the expiry scenario's docstring line
    assert json.loads((tmp_path / "report.json").read_text())["confirm_each"] is True


@pytest.mark.parametrize("answer", ["q\n", "Q\n", ""])   # "" is end of input (Ctrl-D)
def test_confirm_each_q_aborts_like_ctrl_c(tmp_path, monkeypatch, capsys, answer):
    ran = _record_scenarios(monkeypatch)
    (tmp_path / "report.json").write_text('{"level": "L1 PASS"}')
    monkeypatch.setattr(sys, "stdin", _Stdin("\n" + answer))
    assert run.main(ARGS + ["--work", str(tmp_path), "--confirm-each"]) == 130
    assert ran == ["boot"]
    assert not (tmp_path / "report.json").exists()
    out = capsys.readouterr()
    assert "PASS" not in out.out and "no report written" in out.err


def test_confirm_each_refuses_without_a_terminal(tmp_path, monkeypatch, capsys):
    ran = _record_scenarios(monkeypatch)
    monkeypatch.setattr(sys, "stdin", _Stdin("\n" * 20, tty=False))
    assert run.main(ARGS + ["--work", str(tmp_path), "--confirm-each"]) == 2
    assert ran == [] and "terminal" in capsys.readouterr().err


def test_without_confirm_each_nothing_is_read(tmp_path, monkeypatch):
    ran = _record_scenarios(monkeypatch)
    stdin = _Stdin("", tty=False)
    monkeypatch.setattr(sys, "stdin", stdin)
    assert run.main(ARGS + ["--work", str(tmp_path)]) == 0
    assert ran == list(run.MODE_SCENARIOS["setpoint"]) and stdin.reads == 0
    assert json.loads((tmp_path / "report.json").read_text())["confirm_each"] is False


def test_every_scenario_has_a_one_line_description():
    from dora_moveit.conformance.arm_l1.scenarios import SCENARIOS
    for name, s in SCENARIOS.items():
        assert run.scenario_summary(name), name


# ---------------------------------------------------------------- end effector

def _flow(scn_dir, scenario="boot", **kw):
    scn_dir.mkdir(parents=True, exist_ok=True)
    flow = yaml.safe_load(run.write_dataflow(scn_dir, scenario, "setpoint", {"path": "x"}, REF_ARM, {}, **kw)
                          .read_text())
    return {n["id"]: n for n in flow["nodes"]}


def test_dataflow_wires_end_effector_only_when_declared(tmp_path):
    without = _flow(tmp_path / "a")
    assert "end_effector" in without["l1_probe"]["outputs"]
    assert "end_effector" not in without["arm"]["inputs"]
    assert set(without["arm"]["inputs"]) == {"tick", "joint_setpoint", "stop", "estop", "release"}
    with_gripper = _flow(tmp_path / "b", "ee_move", end_effector="gripper")
    assert "end_effector" in with_gripper["l1_probe"]["outputs"]
    assert with_gripper["arm"]["inputs"]["end_effector"] == "l1_probe/end_effector"


def test_probe_env_carries_the_run_defaults(tmp_path):
    d = parse_overrides(["ee_timeout_s=8", "arrival_timeout_s=3"])
    env = _flow(tmp_path / "a", d=d)["l1_probe"]["env"]
    assert ContractDefaults(**json.loads(env["L1_DEFAULTS"])) == d
    assert probe.script_defaults({"L1_DEFAULTS": env["L1_DEFAULTS"]}) == d
    assert probe.script_defaults({}) == DEFAULTS
    plain = _flow(tmp_path / "b")["l1_probe"]["env"]
    assert ContractDefaults(**json.loads(plain["L1_DEFAULTS"])) == DEFAULTS


def test_run_l1_runs_the_e_scenarios_after_the_modes_with_a_gripper(tmp_path, monkeypatch):
    ran = _record_scenarios(monkeypatch)
    flows = []
    real = run.write_dataflow
    monkeypatch.setattr(run, "write_dataflow", lambda *a, **k: flows.append(k.get("end_effector")) or real(*a, **k))
    report = run.run_l1("x.py", "setpoint", REF_ARM, tmp_path / "a", log=lambda s: None, end_effector="gripper")
    setpoint = list(run.MODE_SCENARIOS["setpoint"])
    assert ran == setpoint + ["ee_move", "ee_estop", "ee_bad", "ee_stop"]
    assert flows == ["gripper"] * len(ran) and report["end_effector"] == "gripper"
    ran.clear()
    report = run.run_l1("x.py", "setpoint", REF_ARM, tmp_path / "b", log=lambda s: None)
    assert ran == setpoint and report["end_effector"] is None
    ran.clear()
    run.run_l1("x.py", "setpoint", REF_ARM, tmp_path / "c", only="E", log=lambda s: None, end_effector="gripper")
    assert ran == ["ee_move", "ee_estop", "ee_bad", "ee_stop"]
    ran.clear()
    run.run_l1("x.py", "trajectory", REF_ARM, tmp_path / "d", only="E3", log=lambda s: None, end_effector="gripper")
    assert ran == ["ee_bad"]
    with pytest.raises(UsageError):
        run.run_l1("x.py", "setpoint", REF_ARM, tmp_path / "e", log=lambda s: None, end_effector="hand")


def test_main_end_effector_flag(tmp_path, monkeypatch):
    ran = _record_scenarios(monkeypatch)
    assert run.main(ARGS + ["--work", str(tmp_path), "--only", "E1", "--end-effector", "gripper"]) == 0
    assert ran == ["ee_move"]
    assert json.loads((tmp_path / "report.json").read_text())["end_effector"] == "gripper"


# ---------------------------------------------------------------- contract 1.2: what A9 needs from the probe

def test_probe_records_tx_mono_ns_on_every_stop_it_sends(tmp_path):
    import time
    sent = []

    class Node:
        def send_output(self, port, value):
            sent.append((port, time.monotonic_ns()))

    rec = probe.Recorder(tmp_path / "record.jsonl")
    before = time.monotonic_ns()
    probe.send(Node(), rec, "stop", {"id": "s1"})
    probe.send(Node(), rec, "joint_setpoint", {"seq": 0})
    probe.send(Node(), rec, "stop", b"\xff")  # not JSON: still a stop line with its send time
    rec.close()
    lines = [json.loads(x) for x in (tmp_path / "record.jsonl").read_text().splitlines()]
    assert [(x["dir"], x["port"]) for x in lines] == [("sent", "stop"), ("sent", "joint_setpoint"), ("sent", "stop")]
    assert [p for p, _ in sent] == ["stop", "joint_setpoint", "stop"]
    assert lines[0]["msg"] == {"id": "s1"}
    assert before <= lines[0]["tx_mono_ns"] <= sent[0][1]  # taken before the message goes out
    assert "tx_mono_ns" not in lines[1]
    assert lines[2]["raw"] == "ff" and lines[2]["tx_mono_ns"] <= sent[2][1]


def test_probe_inputs_from_the_adapter_have_a_large_queue(tmp_path):
    inputs = _flow(tmp_path / "a")["l1_probe"]["inputs"]
    for port in ("arm_joint_state", "arm_status"):
        assert inputs[port] == {"source": f"arm/{port}", "queue_size": run.PROBE_QUEUE_SIZE}
    assert run.PROBE_QUEUE_SIZE >= 1000  # 10 s of 100 Hz states: a probe stall is no false seq gap
    assert inputs["tick"] == run.TICK


# ---------------------------------------------------------------- lossless probe (dora 1.1 transport)

def test_the_probe_is_lossy_by_default(tmp_path):
    # no queue_policy: a probe that stops draining can never hold the adapter's send_output (a real arm's loop)
    inputs = _flow(tmp_path / "a")["l1_probe"]["inputs"]
    assert all("queue_policy" not in inputs[p] for p in ("arm_joint_state", "arm_status"))


def test_a_lossless_probe_declares_backpressure_on_the_adapters_streams(tmp_path):
    flow = _flow(tmp_path / "a", lossless_probe=True)
    inputs = flow["l1_probe"]["inputs"]
    for port in ("arm_joint_state", "arm_status"):
        assert inputs[port] == {"source": f"arm/{port}", "queue_size": run.PROBE_QUEUE_SIZE,
                                "queue_policy": "backpressure"}
    assert inputs["tick"] == run.TICK
    assert all(isinstance(v, str) for v in flow["arm"]["inputs"].values())  # the adapter's inputs as before


def test_run_l1_writes_every_scenario_with_the_probe_asked_for(tmp_path, monkeypatch):
    _stub(monkeypatch)
    seen = []
    real = run.write_dataflow

    def spy(*a, **kw):
        seen.append(kw.get("lossless_probe"))
        return real(*a, **kw)

    monkeypatch.setattr(run, "write_dataflow", spy)
    report = run.run_l1("x.py", "setpoint", REF_ARM, tmp_path / "a", log=lambda s: None, lossless_probe=True)
    assert seen and all(x is True for x in seen) and report["lossless_probe"] is True
    seen.clear()
    report = run.run_l1("x.py", "setpoint", REF_ARM, tmp_path / "b", log=lambda s: None)
    assert seen and all(x is False for x in seen) and report["lossless_probe"] is False


def test_a_lossless_probe_is_refused_with_confirm_each(tmp_path, monkeypatch):
    # --confirm-each is for a real arm, whose loop a stalled lossless probe could hold for up to 60 s
    _stub(monkeypatch)
    with pytest.raises(UsageError, match="--lossless-probe"):
        run.run_l1("x.py", "setpoint", REF_ARM, tmp_path, log=lambda s: None, confirm_each=True,
                   lossless_probe=True)


def test_the_runner_cli_takes_lossless_probe(tmp_path, monkeypatch):
    seen = {}

    def fake(*a, **kw):
        seen.update(kw)
        raise UsageError("stop here")

    monkeypatch.setattr(run, "run_l1", fake)
    base = ["--adapter", "x.py", "--mode", "setpoint", "--description", str(REF_ARM), "--work", str(tmp_path)]
    assert run.main(base) == 2 and seen["lossless_probe"] is False
    assert run.main(base + ["--lossless-probe"]) == 2 and seen["lossless_probe"] is True
