"""Self-test of the L1 checks: the good reference stand-ins pass, and every bad stand-in is caught.

    python -m dora_moveit.conformance.arm_l1.selftest [--work DIR] [--case NAME ...]

Runs ``arm_l1/run.py``'s L1 run against the reference stand-ins (``dora_moveit/controller/reference_*.py``) on the
reference arm ``ref_arm_package/arms/ref_arm.arm.yaml``. Good stand-ins (both modes): every check PASS, or SKIP
for the other mode. A gripper case runs the stand-in with its fake gripper (``REF_END_EFFECTOR=gripper`` and the
case's ``env``) and the end effector checks (``run_l1(..., end_effector="gripper")``). Bad stand-ins
(``REF_FAULT``): the check named in ``CASES`` must FAIL, and the run must count as evidence: the target scenario
ran with dora exit 0 and left a record and a truth log, the check did not fail for lack of data, and
``A2.state_format`` PASSed (a stand-in that crashed, e.g. on a renamed fault, is not a catch). Prints a table; the
report is ``DIR/selftest_report.json``. Exit 0: every case as expected; 1: a case is not; 2: usage or environment
error.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

CONTROLLER = Path(__file__).resolve().parents[2] / "controller"

from dora_moveit.conformance.arm_l1.checks import ALL, CHECKS  # noqa: E402
from dora_moveit.conformance.arm_l1.run import UsageError, run_l1  # noqa: E402
from dora_moveit.conformance import REF_ARM_PACKAGE  # noqa: E402

REF_ARM = REF_ARM_PACKAGE / "arms" / "ref_arm.arm.yaml"
STAND_INS = {
    "setpoint": CONTROLLER / "reference_setpoint.py",
    "trajectory": CONTROLLER / "reference_trajectory.py",
}


class Case(NamedTuple):
    name: str
    mode: str
    fault: str                # REF_FAULT; "" for a good stand-in
    must_fail: Optional[str]  # check id that must FAIL; None: no check may FAIL
    end_effector: bool = False  # the stand-in's fake gripper, and the end effector checks
    env: Tuple[Tuple[str, str], ...] = ()  # more env for the stand-in


CASES: Sequence[Case] = (
    Case("good_setpoint", "setpoint", "", None),
    Case("good_trajectory", "trajectory", "", None),
    Case("boot_motion", "setpoint", "boot_motion", "A1.boot_still"),
    Case("ignore_expiry", "setpoint", "ignore_expiry", "A4.expiry_stop"),
    Case("stop_never_confirmed", "setpoint", "stop_never_confirmed", "A5.stop_two_step"),
    Case("confirm_while_moving", "setpoint", "confirm_while_moving", "A5.stop_two_step"),
    Case("estop_not_latched", "setpoint", "estop_not_latched", "A6.estop_latched"),
    Case("drop_malformed_estop", "setpoint", "drop_malformed_estop", "A6.estop_malformed"),
    Case("ignore_limits", "setpoint", "ignore_limits", "A7.limits_refused"),
    Case("success_before_arrival", "trajectory", "success_before_arrival", "A3.traj_arrival"),
    Case("velocity_zero", "setpoint", "velocity_zero", "A2.velocity_honest"),
    Case("stamp_seq_skip", "setpoint", "stamp_seq_skip", "A9.source_stamps"),
    Case("stamp_backwards", "setpoint", "stamp_backwards", "A9.source_stamps"),
    Case("stamp_wall_clock", "setpoint", "stamp_wall_clock", "A9.source_stamps"),
    Case("stamp_unstamped_stop", "setpoint", "stamp_unstamped_stop", "A9.source_stamps"),
    Case("stamp_stop_at_read", "setpoint", "stamp_stop_at_read", "A9.source_stamps"),
    Case("good_setpoint_gripper", "setpoint", "", None, True),
    Case("gripper_object", "setpoint", "", None, True, (("REF_GRIPPER_OBJECT", "0.4"),)),  # the close ends blocked
    Case("gripper_opens_on_estop", "setpoint", "gripper_opens_on_estop", "E2.estop_holds", True),
    Case("gripper_accepts_out_of_range", "setpoint", "gripper_accepts_out_of_range", "E3.malformed_refused", True),
    Case("gripper_ignores_estop", "setpoint", "gripper_ignores_estop", "E2.estop_holds", True),
)


def case_env(case: Case) -> Dict[str, str]:
    """The stand-in's env for ``case``."""
    env = {"REF_END_EFFECTOR": "gripper"} if case.end_effector else {}
    env.update(case.env)
    if case.fault:
        env["REF_FAULT"] = case.fault
    return env


def _sanity(case: Case, report: dict, work: Path) -> List[str]:
    """Why a run does not count as evidence (empty: it does). A bad stand-in that failed to start or crashed
    would fail its check for the wrong reason, so its target scenario must have run cleanly and produced data."""
    problems = []
    by_id = {c["id"]: c for c in report["checks"]}
    fmt = by_id.get("A2.state_format", {}).get("status")
    if fmt != "PASS":
        problems.append(f"A2.state_format {fmt}")
    if case.must_fail is not None:
        check = next((c for c in CHECKS if c.id == case.must_fail), None)
        scn = check.scenario.get(case.mode) if check else None
        if scn == ALL:  # a check over every scenario: the stop scenario shows all the faults of the stamps
            scn = "stop"
        if scn is None:
            return problems + [f"{case.must_fail} has no scenario in {case.mode} mode"]
        run = report.get("scenarios", {}).get(scn, {})
        if run.get("exit_code") != 0:
            problems.append(f"dora exit {run.get('exit_code')} in {scn}")
        for f in ("record.jsonl", "truth.jsonl"):
            p = work / scn / f
            if not p.exists() or p.stat().st_size == 0:
                problems.append(f"{scn}/{f} missing or empty")
        detail = by_id.get(case.must_fail, {}).get("detail", "")
        if "no record" in detail or "no truth log" in detail:
            problems.append(f"{case.must_fail} failed for lack of data")
    return problems


def judge_case(case: Case, report: dict, work: Path) -> dict:
    by_id = {c["id"]: c for c in report["checks"]}
    fails = [c["id"] for c in report["checks"] if c["status"] == "FAIL"]
    if case.must_fail is None:
        ok = not fails
        got = "all PASS/SKIP" if ok else "FAIL " + ", ".join(fails)
    else:
        target = by_id.get(case.must_fail, {"status": "missing", "detail": ""})
        ok = target["status"] == "FAIL"
        got = f"{case.must_fail} {target['status']}"
    problems = _sanity(case, report, work)
    if problems:
        ok = False
        got += " (not evidence: " + "; ".join(problems) + ")"
    others = [f for f in fails if f != case.must_fail]
    return {"case": case.name, "mode": case.mode, "fault": case.fault,
            "expect": "no FAIL" if case.must_fail is None else f"{case.must_fail} FAIL",
            "got": got, "other_fails": others, "ok": ok,
            "detail": by_id.get(case.must_fail, {}).get("detail", "") if case.must_fail else ""}


def table(rows: List[dict]) -> str:
    head = ("case", "mode", "expect", "got", "other FAILs", "ok")
    cells = [head] + [(r["case"], r["mode"], r["expect"], r["got"], ", ".join(r["other_fails"]) or "-",
                       "yes" if r["ok"] else "NO") for r in rows]
    widths = [max(len(c[i]) for c in cells) for i in range(len(head))]
    lines = ["  ".join(c[i].ljust(widths[i]) for i in range(len(head))).rstrip() for c in cells]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Self-test of the L1 arm controller checks.")
    p.add_argument("--work", help="work directory (default: a new temporary directory)")
    p.add_argument("--case", action="append", choices=[c.name for c in CASES], help="run only these cases")
    args = p.parse_args(argv)
    work = Path(args.work) if args.work else Path(tempfile.mkdtemp(prefix="arm_l1_selftest_"))
    cases = [c for c in CASES if not args.case or c.name in args.case]
    rows, t0 = [], time.time()
    for case in cases:
        t_case = time.time()
        try:
            report = run_l1(str(STAND_INS[case.mode]), case.mode, REF_ARM, work / case.name, env=case_env(case),
                            log=lambda s: None, end_effector="gripper" if case.end_effector else None,
                            lossless_probe=True)  # the reference stand-ins, never hardware
        except UsageError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        row = judge_case(case, report, work / case.name)
        row["wall_s"] = round(time.time() - t_case, 1)
        rows.append(row)
        print(f"{'ok ' if row['ok'] else 'NO '} {case.name:24s} {row['got']}  ({row['wall_s']:.0f} s)", flush=True)
    total = time.time() - t0
    print()
    print(table(rows))
    ok = all(r["ok"] for r in rows)
    print(f"\nselftest: {'PASS' if ok else 'FAIL'} ({sum(r['ok'] for r in rows)}/{len(rows)} as expected, "
          f"{total:.0f} s)")
    (work / "selftest_report.json").write_text(json.dumps({"ok": ok, "total_s": round(total, 1), "cases": rows},
                                                          indent=2), encoding="utf-8")
    print(f"report: {work / 'selftest_report.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
