"""Self-test of the L0 and L2 conformance checks: the reference package passes, every bad fixture is caught.

    python -m dora_moveit.conformance.selftest [--work DIR] [--level 0|2 ...] [--case NAME ...]

- L0 (no dora): the reference package gives every static check PASS; each bad package under
  ``dora_moveit/tests/conformance/fixtures/bad_packages/`` must FAIL its target check.
- L2 (dora and dora-mujoco, about 20-40 s a case): the reference package's sim adapter gives every L2 check PASS;
  each bad sim stand-in under ``dora_moveit/tests/conformance/fixtures/stand_ins/`` replaces the sim adapter's node
  (``arm_l2.suite.run_l2(sim_override=...)``) and must FAIL its target check. A catch counts only as evidence: the
  dataflow ran (dora exit 0), the record holds arm_joint_state, and ``L2.boot_still`` PASSed (the stand-in started
  and reported its state); a stand-in that crashed would fail its check for the wrong reason.

L1 has its own selftest, ``arm_l1/selftest.py``, against the reference stand-ins' faults.
Prints a line per case; the report is ``DIR/selftest_report.json``. Exit 0: every case as expected; 1: a case is
not; 2: usage or environment error (also: no source checkout, so no fixtures).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import List, NamedTuple, Optional, Sequence


from dora_moveit.identity import core_identity  # noqa: E402
from dora_moveit.conformance.arm_check.static_checks import run_static  # noqa: E402
from dora_moveit.conformance.arm_l1.run import UsageError  # noqa: E402
from dora_moveit.conformance.arm_l2.checks import load_record  # noqa: E402
from dora_moveit.conformance.arm_l2.suite import run_l2  # noqa: E402
from dora_moveit.conformance import REF_ARM_PACKAGE  # noqa: E402

_CHECKOUT = core_identity()["path"]  # None unless this is a source checkout
CORE_ROOT = Path(_CHECKOUT) if _CHECKOUT else None
REF = REF_ARM_PACKAGE
ARM = "ref_arm"
# the fixtures (bad packages, stand-in simulators) live with the tests, in a source checkout only
FIXTURES = (CORE_ROOT / "dora_moveit" / "tests" / "conformance" / "fixtures" if CORE_ROOT else Path("fixtures"))
BAD = FIXTURES / "bad_packages"
STAND_INS = FIXTURES / "stand_ins"


class Case(NamedTuple):
    name: str
    level: int
    package: Path
    stand_in: Optional[Path]   # L2: replaces the sim adapter's node
    must_fail: Optional[str]   # the check that must FAIL; None: every check must PASS


CASES: Sequence[Case] = (
    Case("ref_l0", 0, REF, None, None),
    Case("newer_requires", 0, BAD / "newer_requires", None, "static.manifest"),
    Case("missing_adapter_path", 0, BAD / "missing_adapter_path", None, "static.adapters"),
    Case("sim_model_missing", 0, BAD / "sim_model_missing", None, "static.adapters"),
    Case("fragment_to_setpoint", 0, BAD / "fragment_to_setpoint", None, "static.render"),
    Case("fragment_gate_id", 0, BAD / "fragment_gate_id", None, "static.render"),
    Case("app_wired_to_arm_commands", 0, BAD / "app_wired_to_arm_commands", None, "static.render"),
    Case("adapter_reads_planner", 0, BAD / "adapter_reads_planner", None, "static.render"),
    Case("deprecated_core_port", 0, BAD / "deprecated_core_port", None, "static.ports"),
    Case("read_flow_unpinned_enable", 0, BAD / "read_flow_unpinned_enable", None, "static.safety_env"),
    Case("read_adapter_unpinned", 0, BAD / "read_adapter_unpinned", None, "static.safety_env"),
    Case("ref_sim", 2, REF, None, None),
    Case("sim_frozen", 2, REF, STAND_INS / "sim_frozen.py", "L2.reach"),
    Case("sim_no_stop_confirm", 2, REF, STAND_INS / "sim_no_stop_confirm.py", "L2.stop"),
)


def _l2_evidence(result: dict) -> List[str]:
    """Why an L2 run does not count as evidence (empty: it does)."""
    problems = []
    if result.get("exit_code") != 0:
        problems.append(f"dora exit {result.get('exit_code')}")
    record = result.get("record")
    if not record or not any(e["event"] == "state" for e in load_record(Path(record))):
        problems.append("no arm_joint_state in the record")
    boot = next((c for c in result["checks"] if c["id"] == "L2.boot_still"), {})
    if boot.get("status") != "PASS":
        problems.append(f"L2.boot_still {boot.get('status')}")
    return problems


def run_case(case: Case, work: Path) -> dict:
    """Run one case; ``{case, expect, got, ok, other_fails, checks}``."""
    t0 = time.time()
    if case.level == 0:
        checks = [c.as_dict() for c in run_static([case.package], ARM, work / "ws", CORE_ROOT)]
        problems: List[str] = []
    else:
        result = run_l2([case.package], ARM, work / "ws", work, {}, sim_override=case.stand_in, log=lambda s: None)
        checks = result["checks"]
        problems = _l2_evidence(result)
    by_id = {c["id"]: c for c in checks}
    fails = [c["id"] for c in checks if c["status"] == "FAIL"]
    if case.must_fail is None:
        ok = all(c["status"] == "PASS" for c in checks)
        got = "all PASS" if ok else ", ".join(f"{c['id']} {c['status']}" for c in checks if c["status"] != "PASS")
    else:
        target = by_id.get(case.must_fail, {"status": "missing"})
        ok = target["status"] == "FAIL"
        got = f"{case.must_fail} {target['status']}"
    if problems:
        ok = False
        got += " (not evidence: " + "; ".join(problems) + ")"
    return {"case": case.name, "level": f"L{case.level}",
            "expect": "all PASS" if case.must_fail is None else f"{case.must_fail} FAIL", "got": got, "ok": ok,
            "other_fails": [f for f in fails if f != case.must_fail],
            "detail": by_id.get(case.must_fail, {}).get("detail", "") if case.must_fail else "",
            "wall_s": round(time.time() - t0, 1), "checks": checks}


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Self-test of the L0 and L2 conformance checks.")
    p.add_argument("--work", help="work directory (default: a new temporary directory)")
    p.add_argument("--level", action="append", type=int, choices=(0, 2), help="only the cases of these levels")
    p.add_argument("--case", action="append", choices=[c.name for c in CASES], help="only these cases")
    args = p.parse_args(argv)
    if CORE_ROOT is None or not BAD.is_dir() or not STAND_INS.is_dir():
        print("error: the selftest needs the bad-package and stand-in fixtures, which are in a source checkout "
              f"of the core only (not found: {FIXTURES}); run it from a source checkout", file=sys.stderr)
        return 2
    work = Path(args.work) if args.work else Path(tempfile.mkdtemp(prefix="conformance_selftest_"))
    cases = [c for c in CASES if (not args.level or c.level in args.level) and (not args.case or c.name in args.case)]
    rows, t0 = [], time.time()
    for case in cases:
        try:
            row = run_case(case, work / case.name)
        except UsageError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        rows.append(row)
        print(f"{'ok ' if row['ok'] else 'NO '} {row['level']} {case.name:26s} expect {row['expect']}: {row['got']}"
              f"{'  (other FAILs: ' + ', '.join(row['other_fails']) + ')' if row['other_fails'] else ''}"
              f"  ({row['wall_s']:.0f} s)", flush=True)
    total = time.time() - t0
    ok = all(r["ok"] for r in rows)
    print(f"\nselftest: {'PASS' if ok else 'FAIL'} ({sum(r['ok'] for r in rows)}/{len(rows)} as expected, "
          f"{total:.0f} s)")
    work.mkdir(parents=True, exist_ok=True)
    (work / "selftest_report.json").write_text(json.dumps({"ok": ok, "total_s": round(total, 1), "cases": rows},
                                                          indent=2), encoding="utf-8")
    print(f"report: {work / 'selftest_report.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
