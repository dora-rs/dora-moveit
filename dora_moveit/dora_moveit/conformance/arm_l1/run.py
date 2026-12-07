"""L1 conformance run of an arm adapter node against the arm controller contract (docs/ARM_CONTROLLER_CONTRACT.md).

    python -m dora_moveit.conformance.arm_l1.run --adapter "<dora node path | python -m module>" \\
        --mode setpoint|trajectory --description <arm.yaml> --work DIR [--env K=V ...] [--set K=V ...] [--only <id prefix>]
        [--end-effector gripper] [--confirm-each]

For every scenario of the mode it writes ``DIR/<scenario>/dataflow.yml`` (the probe and the adapter under test,
which gets ``ROBOT_DESCRIPTION`` and ``ARM_TRUTH_LOG``), runs ``dora run <yml> --stop-after <length + 3>s``, then
judges the probe's record and the truth log. With ``--end-effector gripper`` (the adapter declares a gripper) the
gripper scenarios run after the mode's, and the adapter's input ``end_effector`` is wired in every scenario; without
it the end effector checks are SKIP. Prints one line per check and ``level: L1 PASS|FAIL`` (with
``(overridden: K=V)`` after it when ``--set`` changed a tolerance); the report is ``DIR/report.json``. Exit 0: no
FAIL; 1: a check failed; 2: usage or environment error; 130: interrupted. Ctrl-C, SIGTERM or SIGHUP: a guard process
forwards exactly one SIGINT to ``dora run``, which has up to 15 s to stop the adapter gracefully (then SIGTERM, SIGKILL
5 s later); no further scenario starts and no report is written. On Linux the guard also forwards one SIGINT if this
process is killed.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import yaml

from dora_moveit.conformance._dora_guard import guarded, pdeathsig_preexec  # noqa: E402
from dora_moveit.conformance.arm_l1.checks import (  # noqa: E402
    ALL, CHECKS, CheckResult, Recording, load_recording, source_stamps_detail, stamped_counts)
from dora_moveit.conformance.arm_l1.scenarios import (  # noqa: E402
    EE_SCENARIOS, MODE_SCENARIOS, SCENARIOS, Arm, planned_duration)
from dora_moveit.controller.messages import DEFAULTS, ContractDefaults  # noqa: E402
from dora_moveit.controller.truth import read_end_effector_truth, read_truth  # noqa: E402
from dora_moveit.description.arm import load_arm_description  # noqa: E402

PROBE_MODULE = "dora_moveit.conformance.arm_l1.probe"
STARTUP_MARGIN_S = 3.0
TICK = "dora/timer/millis/10"
PROBE_QUEUE_SIZE = 1000  # the probe's inputs from the adapter: a stall of the probe is never a lost message (A9)
# A lossless probe (``lossless_probe``, opt-in) also declares this on those inputs. In dora 1.1 an output with a
# backpressure consumer is pinned to the daemon path: the direct zenoh path drops samples under congestion
# (CongestionControl::Drop), which A9 would read as the adapter's seq gap. The price: a consumer that stops draining
# holds the producer's send_output (dora-daemon 1.1: up to 60 s), so it is only for an adapter that is not hardware
# (fake, sim, stand-in); a real arm's loop must never wait on the probe.
PROBE_QUEUE_POLICY = "backpressure"
ADAPTER_INPUTS = {
    "setpoint": ("joint_setpoint", "stop", "estop", "release"),
    "trajectory": ("joint_trajectory", "stop", "estop", "release"),
}
END_EFFECTORS = ("gripper",)  # what --end-effector accepts (the manifest's end_effector.kind)
PROBE_OUTPUTS = ("joint_setpoint", "joint_trajectory", "stop", "estop", "release", "end_effector")
# the adapter is told its inputs closed when the probe exits; only ``upstream`` needs it to keep running after
KEEP_RUNNING = {"upstream"}
INTERRUPT_GRACE_S = 15.0    # after Ctrl-C: how long dora run gets to stop its nodes (the adapter's graceful exit)
TERM_GRACE_S = 5.0          # then SIGTERM; SIGKILL this long after it


class UsageError(Exception):
    pass


def dora_env() -> Dict[str, str]:
    """Environment for dora and its nodes: this interpreter's environment first on PATH, no ROS paths."""
    env = dict(os.environ)
    for k in ("PYTHONPATH", "AMENT_PREFIX_PATH"):
        env.pop(k, None)
    bindir = str(Path(sys.prefix) / "bin")
    env["PATH"] = bindir + os.pathsep + env.get("PATH", "")
    if sys.prefix != sys.base_prefix:
        env["VIRTUAL_ENV"] = sys.prefix
    return env


def find_dora(env: Dict[str, str]) -> Optional[str]:
    return shutil.which("dora", path=env.get("PATH"))


def adapter_node(adapter: str) -> Dict[str, object]:
    """``path``/``args`` of the node under test: ``python -m <module> [args]`` or ``<path> [args]``."""
    parts = shlex.split(adapter)
    if not parts:
        raise UsageError("--adapter is empty")
    if len(parts) >= 3 and Path(parts[0]).name.startswith("python") and parts[1] == "-m":
        node = {"path": sys.executable, "args": " ".join(shlex.quote(p) for p in parts[1:])}
        return node
    path = Path(parts[0])
    if path.exists():
        path = path.resolve()
    elif os.sep in parts[0]:
        raise UsageError(f"--adapter: {parts[0]} does not exist")
    node = {"path": str(path)}
    if len(parts) > 1:
        node["args"] = " ".join(shlex.quote(p) for p in parts[1:])
    return node


def write_dataflow(scn_dir: Path, scenario: str, mode: str, adapter: Dict[str, object], description: Path,
                   env: Dict[str, str], d: ContractDefaults = DEFAULTS, end_effector: Optional[str] = None,
                   lossless_probe: bool = False) -> Path:
    """The scenario's dataflow. The probe builds its script with ``d`` (env ``L1_DEFAULTS``); the adapter's input
    ``end_effector`` is wired only when ``end_effector`` is given (the probe always has that output);
    ``lossless_probe``: the probe's inputs from the adapter declare ``PROBE_QUEUE_POLICY`` (see there)."""
    stream = {"queue_size": PROBE_QUEUE_SIZE}
    if lossless_probe:
        stream["queue_policy"] = PROBE_QUEUE_POLICY
    probe = {
        "id": "l1_probe",
        "path": sys.executable,
        "args": f"-m {PROBE_MODULE}",
        "inputs": dict({"tick": TICK}, **{p: dict({"source": f"arm/{p}"}, **stream)
                                          for p in ("arm_joint_state", "arm_status")}),
        "outputs": list(PROBE_OUTPUTS),
        "env": {"L1_SCENARIO": scenario, "L1_MODE": mode, "L1_DESCRIPTION": str(description),
                "L1_RECORD": str(scn_dir / "record.jsonl"),
                "L1_DEFAULTS": json.dumps(dataclasses.asdict(d), separators=(",", ":"))},
    }
    inputs = ADAPTER_INPUTS[mode] + (("end_effector",) if end_effector else ())
    arm = dict(adapter)
    arm.update({
        "id": "arm",
        "inputs": dict({"tick": TICK}, **{p: f"l1_probe/{p}" for p in inputs}),
        "outputs": ["arm_joint_state", "arm_status"],
        "env": dict(env, ROBOT_DESCRIPTION=str(description), ARM_TRUTH_LOG=str(scn_dir / "truth.jsonl")),
    })
    path = scn_dir / "dataflow.yml"
    path.write_text(yaml.safe_dump({"nodes": [probe, arm]}, sort_keys=False), encoding="utf-8")
    return path


def _say(text: str) -> None:
    try:
        print(f"[l1] {text}", file=sys.stderr, flush=True)
    except OSError:
        pass  # the terminal is gone (SIGHUP): stopping the arm matters more than the message


# Ctrl-C, a closed terminal and a plain kill all take the same graceful path while a scenario runs.
GRACEFUL_SIGNALS = tuple(getattr(signal, n) for n in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, n))


def _ignore_graceful_signals() -> None:
    for s in GRACEFUL_SIGNALS:
        signal.signal(s, signal.SIG_IGN)


def _interrupted(signum, frame) -> None:
    _ignore_graceful_signals()  # first thing: a fast second signal cannot escape the forward and the wait
    raise KeyboardInterrupt


def _wait(proc: subprocess.Popen, timeout: float) -> bool:
    """Wait up to ``timeout`` s for ``proc``. True: it exited."""
    try:
        proc.wait(timeout=timeout)
        return True
    except subprocess.TimeoutExpired:
        return False


def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(proc.pid, sig)  # the guard leads the group and dora run stays in it, so both get it; dora 1.1 runs its nodes in their
        # own process groups and stops them itself on SIGTERM
    except ProcessLookupError:
        pass


def run_dora(cmd: Sequence[str], cwd: Path, env: Dict[str, str], log, grace_s: float = INTERRUPT_GRACE_S,
             term_grace_s: float = TERM_GRACE_S) -> int:
    """Run ``dora run`` to its end; returns its exit code.

    On Ctrl-C, SIGTERM or SIGHUP (a closed terminal) the guard forwards exactly one SIGINT to dora run, so it stops
    the dataflow and the adapter node gets its graceful stop (a real arm's node may damp and disable its motors).
    The guard runs in its own session, so the terminal's Ctrl-C reaches only this process; on Linux the guard also
    forwards one SIGINT if this process dies (even by SIGKILL). From the first signal on, further
    ones are ignored. The runner waits up to ``grace_s`` without killing; only after that SIGTERM, and SIGKILL
    ``term_grace_s`` later. Then the handlers are restored and KeyboardInterrupt is raised again, so no further
    scenario starts and no report is written.

    The command runs under a small single-threaded guard (``_dora_guard``) that forwards that one SIGINT and drops
    repeats, so a killed runner cannot give dora two.
    """
    main_thread = threading.current_thread() is threading.main_thread()
    saved = {s: signal.getsignal(s) for s in GRACEFUL_SIGNALS} if main_thread else {}
    try:
        for s in saved:
            signal.signal(s, _interrupted)
        proc = subprocess.Popen(guarded(cmd), cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=pdeathsig_preexec())
        try:
            return proc.wait()
        except KeyboardInterrupt:
            if main_thread:
                _ignore_graceful_signals()
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            _say(f"interrupted: sent SIGINT to dora run; waiting up to {grace_s:.0f} s for the adapter to stop "
                 f"(further Ctrl-C is ignored)")
            if not _wait(proc, grace_s):
                _say(f"dora run did not exit within {grace_s:.0f} s: SIGTERM")
                _signal_group(proc, signal.SIGTERM)
                if not _wait(proc, term_grace_s):
                    _say(f"dora run did not exit within {term_grace_s:.0f} s of SIGTERM: SIGKILL")
                    _signal_group(proc, signal.SIGKILL)
                    proc.wait()
            _say(f"dora run exited ({proc.returncode})")
            raise
    finally:
        for s, h in saved.items():
            signal.signal(s, h)


def scenario_summary(name: str) -> str:
    """The first line of the scenario's docstring (what it will do to the arm)."""
    doc = (SCENARIOS[name].build.__doc__ or "").strip()
    return doc.splitlines()[0].strip() if doc else ""


def _confirm(i: int, n: int, scenario: str) -> None:
    """--confirm-each: name the next scenario and wait for Enter; ``q`` (or end of input) stops like Ctrl-C."""
    sys.stderr.write(f"\n[l1] [{i}/{n}] {scenario}: {scenario_summary(scenario)}\n"
                     f"[l1] check that the arm is still and clear; Enter runs it, q + Enter stops: ")
    sys.stderr.flush()
    line = sys.stdin.readline()
    if not line or line.strip().lower() == "q":
        _say(f"stopped before {scenario}")
        raise KeyboardInterrupt


def run_scenario(dora: str, scn_dir: Path, scenario: str, length: float, denv: Dict[str, str]) -> dict:
    yml = scn_dir / "dataflow.yml"
    cmd = [dora, "run", str(yml), "--stop-after", f"{int(round((length + STARTUP_MARGIN_S) * 1000))}ms"]
    if scenario not in KEEP_RUNNING:
        cmd.append("--exit-when-nodes-finish")
    t0 = time.time()
    with (scn_dir / "dora.log").open("w", encoding="utf-8") as log:
        code = run_dora(cmd, scn_dir, denv, log)
    return {"exit_code": code, "length_s": round(length, 2), "wall_s": round(time.time() - t0, 2),
            "command": " ".join(shlex.quote(c) for c in cmd)}


def judge(mode: str, spec, lower, upper, d: ContractDefaults, work: Path, scenarios: Sequence[str],
          only: Optional[str], end_effector: Optional[str] = None) -> List[CheckResult]:
    """One result per selected check. An end effector check is SKIP without ``end_effector``; otherwise it gets the
    gripper's truth rows (``read_end_effector_truth``) as its truth."""
    records: Dict[str, Recording] = {}
    truths: Dict[str, list] = {}
    ee_truths: Dict[str, list] = {}
    for s in scenarios:
        rp, tp = work / s / "record.jsonl", work / s / "truth.jsonl"
        records[s] = load_recording(rp, mode=mode) if rp.exists() else Recording([], mode=mode)
        truths[s] = read_truth(tp) if tp.exists() else []
        ee_truths[s] = read_end_effector_truth(tp) if end_effector and tp.exists() else []
    results = []
    for c in CHECKS:
        if only and not c.id.startswith(only):
            continue
        if c.needs == "end_effector" and not end_effector:
            results.append(CheckResult(c.id, "SKIP", "the adapter declares no end effector"))
            continue
        scn = c.scenario.get(mode)
        scn_truths = ee_truths if c.needs == "end_effector" else truths
        if scn is None:
            results.append(c.func(Recording([], mode=mode), [], spec, lower, upper, d))
        elif scn == ALL:
            fails, per = [], []
            for s in scenarios:
                r = c.func(records[s], truths[s], spec, lower, upper, d)
                per.append(r)
                if r.status == "FAIL":
                    fails.append(f"{s}: {r.detail}")
            if fails:
                results.append(CheckResult(c.id, "FAIL", "; ".join(fails)))
            elif c.id == "A2.state_format":
                results.append(CheckResult(c.id, "PASS", f"every arm_joint_state of {len(scenarios)} scenarios in "
                                                         f"format with the description's names"))
            elif all(r.status == "SKIP" for r in per):
                results.append(CheckResult(c.id, "SKIP", per[0].detail))
            elif c.id == "A9.source_stamps":  # the counts summed over the scenarios that PASSed
                passed = [stamped_counts(records[s]) for s, r in zip(scenarios, per) if r.status == "PASS"]
                results.append(CheckResult(c.id, "PASS", f"{len(passed)} scenarios, in all: " + source_stamps_detail(
                    sum(n for n, _ in passed), sum(n for _, n in passed))))
            else:
                results.append(CheckResult(c.id, "PASS", f"{len(scenarios)} scenarios: {per[-1].detail}"))
        else:
            missing = [] if records[scn].events else ["no record"]
            if not scn_truths[scn]:
                missing.append("no truth log")
            if missing:
                results.append(CheckResult(c.id, "FAIL", f"scenario {scn}: {' and '.join(missing)} "
                                                         f"(see {work / scn / 'dora.log'})"))
            else:
                results.append(c.func(records[scn], scn_truths[scn], spec, lower, upper, d))
    return results


def run_l1(adapter: str, mode: str, description: Path, work: Path, env: Optional[Dict[str, str]] = None,
           only: Optional[str] = None, log: Callable[[str], None] = print, d: ContractDefaults = DEFAULTS,
           confirm_each: bool = False, end_effector: Optional[str] = None, lossless_probe: bool = False) -> dict:
    """Run the scenarios, judge, write ``work/report.json``; returns the report.

    ``confirm_each``: before each scenario, name it and wait for Enter on the terminal (stdin); ``q`` stops the run
    like Ctrl-C. Refused (UsageError) when stdin is not a terminal.

    ``end_effector`` (``"gripper"``, the adapter declares one): the gripper scenarios the selected end effector
    checks need run after the mode's, and every scenario wires the adapter's input ``end_effector``. ``None``: those
    checks are SKIP.

    ``lossless_probe``: the probe's inputs from the adapter declare ``queue_policy: backpressure`` (see
    ``PROBE_QUEUE_POLICY``): no message is lost in transport, but a stalled probe holds the adapter's sends. Only for
    an adapter that is not hardware; refused with ``confirm_each`` (a real arm). Recorded in the report.
    """
    if lossless_probe and confirm_each:
        raise UsageError("--lossless-probe lets a stalled probe hold the adapter's send_output (up to 60 s in dora "
                         "1.1) and --confirm-each is for a real arm: refusing both together")
    if confirm_each and not (sys.stdin is not None and sys.stdin.isatty()):
        raise UsageError("--confirm-each waits for Enter before each scenario and needs a terminal on stdin; "
                         "refusing to run non-interactively")
    if mode not in MODE_SCENARIOS:
        raise UsageError(f"--mode must be setpoint or trajectory, not {mode!r}")
    if end_effector is not None and end_effector not in END_EFFECTORS:
        raise UsageError(f"--end-effector must be one of {', '.join(END_EFFECTORS)}, not {end_effector!r}")
    description = Path(description).resolve()
    if not description.exists():
        raise UsageError(f"--description {description} does not exist")
    try:
        desc = load_arm_description(description)
    except Exception as exc:  # noqa: BLE001 - any loader error is a usage error here
        raise UsageError(f"--description {description}: {exc}") from exc
    if only and not any(c.id.startswith(only) for c in CHECKS):
        raise UsageError(f"--only {only!r} matches no check id")
    node = adapter_node(adapter)
    denv = dora_env()
    dora = find_dora(denv)
    if dora is None:
        raise UsageError("dora not found (put the dora CLI on PATH or in this interpreter's environment)")
    arm = Arm.from_description(desc)
    spec = arm.spec
    lower = {c.name: [j.lower for j in c.joints] for c in desc.chains}
    upper = {c.name: [j.upper for j in c.joints] for c in desc.chains}

    selected = [c for c in CHECKS if not only or c.id.startswith(only)]
    needed = set()
    for c in selected:
        if c.needs == "end_effector" and not end_effector:
            continue
        s = c.scenario.get(mode)
        needed.update(MODE_SCENARIOS[mode] if s == ALL else ([s] if s else []))
    scenarios = [s for s in MODE_SCENARIOS[mode] + EE_SCENARIOS if s in needed]

    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    (work / "report.json").unlink(missing_ok=True)  # an interrupted run must not leave an earlier run's report
    runs = {}
    for i, s in enumerate(scenarios, 1):
        if confirm_each:
            _confirm(i, len(scenarios), s)
        scn_dir = work / s
        scn_dir.mkdir(parents=True, exist_ok=True)
        for f in ("record.jsonl", "truth.jsonl"):  # the truth log appends: every run starts fresh
            (scn_dir / f).unlink(missing_ok=True)
        write_dataflow(scn_dir, s, mode, node, description, dict(env or {}), d=d, end_effector=end_effector,
                       lossless_probe=lossless_probe)
        length = planned_duration(s, arm, mode, d)
        runs[s] = run_scenario(dora, scn_dir, s, length, denv)
        log(f"  ran {s} ({runs[s]['wall_s']:.1f} s, dora exit {runs[s]['exit_code']})")

    results = judge(mode, spec, {c: np.array(v) for c, v in lower.items()},
                    {c: np.array(v) for c, v in upper.items()}, d, work, scenarios, only, end_effector=end_effector)
    failed = any(r.status == "FAIL" for r in results)
    overridden = {f.name: getattr(d, f.name) for f in dataclasses.fields(d)
                  if getattr(d, f.name) != getattr(DEFAULTS, f.name)}
    level = "L1 FAIL" if failed else "L1 PASS"
    if overridden:
        level += " (overridden: " + ", ".join(f"{k}={v:g}" for k, v in overridden.items()) + ")"
    report = {"adapter": adapter, "mode": mode, "description": str(description), "env": env or {}, "only": only,
              "end_effector": end_effector, "level": level, "failed": failed, "defaults_overridden": overridden,
              "partial": bool(only), "confirm_each": confirm_each, "lossless_probe": lossless_probe, "scenarios": runs,
              "checks": [{"id": r.id, "status": r.status, "detail": r.detail} for r in results]}
    (work / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _env_pairs(values: Sequence[str]) -> Dict[str, str]:
    out = {}
    for v in values:
        if "=" not in v:
            raise UsageError(f"--env {v!r}: expected K=V")
        k, val = v.split("=", 1)
        out[k] = val
    return out


def parse_overrides(values: Sequence[str]) -> ContractDefaults:
    """``K=V`` pairs (``--set``) -> the contract defaults with those fields replaced; V a finite positive number."""
    names = [f.name for f in dataclasses.fields(ContractDefaults)]
    kv = {}
    for v in values:
        k, sep, val = v.partition("=")
        if not sep:
            raise UsageError(f"--set {v!r}: expected K=V")
        if k not in names:
            raise UsageError(f"--set {k}: unknown field; choose from {', '.join(names)}")
        try:
            x = float(val)
        except ValueError:
            raise UsageError(f"--set {v!r}: {val!r} is not a number") from None
        if not math.isfinite(x) or x <= 0:
            raise UsageError(f"--set {v!r}: the value must be a finite number above 0")
        kv[k] = x
    return dataclasses.replace(DEFAULTS, **kv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="L1 conformance run of an arm adapter node (arm controller contract).")
    p.add_argument("--adapter", required=True, help='dora node path, or "python -m <module>"')
    p.add_argument("--mode", required=True, choices=sorted(MODE_SCENARIOS))
    p.add_argument("--description", required=True, help="arm description file (arm.yaml)")
    p.add_argument("--work", required=True, help="work directory (dataflows, records, truth logs, report.json)")
    p.add_argument("--env", action="append", default=[], metavar="K=V", help="extra env for the adapter node")
    p.add_argument("--set", action="append", default=[], metavar="K=V", dest="overrides",
                   help="override a contract tolerance, e.g. arrival_tolerance=0.04 (repeatable); recorded in the report")
    p.add_argument("--only", help="only checks whose id starts with this (and the scenarios they need)")
    p.add_argument("--end-effector", choices=END_EFFECTORS,
                   help="the adapter drives a gripper (input end_effector): also run the end effector checks")
    p.add_argument("--confirm-each", action="store_true",
                   help="before each scenario, name it and wait for Enter on the terminal (q + Enter stops); "
                        "use it on a real arm")
    p.add_argument("--lossless-probe", action="store_true",
                   help="the probe's inputs from the adapter declare queue_policy: backpressure, so dora 1.1 loses "
                        "no message on the way (no false A9 gap); a stalled probe then holds the adapter's sends: "
                        "only for a fake, simulated or stand-in adapter, never a real arm")
    args = p.parse_args(argv)
    try:
        d = parse_overrides(args.overrides)
        report = run_l1(args.adapter, args.mode, Path(args.description), Path(args.work), _env_pairs(args.env),
                        args.only, d=d, confirm_each=args.confirm_each, end_effector=args.end_effector,
                        lossless_probe=args.lossless_probe)
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        try:
            print("interrupted: no further scenario started, no report written", file=sys.stderr)
        except OSError:
            pass
        return 130
    for c in report["checks"]:
        print(f"{c['status']} {c['id']} {c['detail']}")
    print(f"level: {report['level']}" + (f" (partial: --only {args.only})" if args.only else ""))
    print(f"report: {Path(args.work).resolve() / 'report.json'}")
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
