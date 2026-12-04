"""Conformance checks of an arm package (docs/INTEGRATION.md; README.md here).

    python tools/conformance/run.py check --package DIR [--package DIR ...] --arm ARM --level 0|1|2
                                          --workspace DIR [--work DIR] [--report FILE] [--set NAME=VALUE ...]

Prints one line ``<PASS|FAIL|SKIP> <id> <detail>`` per check and ``level: L<n>`` (``none`` when not even L0 is
reached); the report is ``<work>/report.json`` (``--work`` defaults to ``<workspace>/conformance/<arm>``).
Exit 0: the requested level was reached; 1: it was not; 2: usage error. L0 needs no dora.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from arm_check.report import Check, git_commit, level_of, write_report  # noqa: E402
from arm_check.static_checks import run_static_detailed  # noqa: E402
from dora_moveit.controller.messages import ContractDefaults  # noqa: E402

CORE_ROOT = HERE.parents[1]


class UsageError(Exception):
    pass


def parse_overrides(values: Sequence[str]) -> Dict[str, float]:
    """``--set name=value``: a contract default (the same names and meaning as ``arm_l1/run.py --set``)."""
    out: Dict[str, float] = {}
    fields = list(ContractDefaults.__dataclass_fields__)
    for item in values:
        name, eq, text = item.partition("=")
        if not eq or not name:
            raise UsageError(f"--set {item!r}: expected name=value")
        if name not in fields:
            raise UsageError(f"--set {name}: not a contract default (has {fields})")
        try:
            out[name] = float(text)
        except ValueError:
            raise UsageError(f"--set {item!r}: {text!r} is not a number") from None
    return out


def _say(check: Check) -> None:
    print(f"{check.status} {check.id} {check.detail}".rstrip(), flush=True)


def cmd_check(args: argparse.Namespace) -> int:
    if args.level > 0:
        raise UsageError(f"level {args.level} comes in a later task")
    overrides = parse_overrides(args.overrides)
    workspace = Path(args.workspace).resolve()
    work = Path(args.work).resolve() if args.work else workspace / "conformance" / args.arm
    packages: List[Path] = [Path(p) for p in args.package]

    l0, renders = run_static_detailed(packages, args.arm, workspace, CORE_ROOT, overrides)
    for c in l0:
        _say(c)
    level = level_of({0: l0})
    print(f"level: {level}", flush=True)

    payload = {
        "tool": "dora-moveit conformance check",
        "core_commit": git_commit(CORE_ROOT),
        "packages": [{"name": _package_name(p), "path": str(p.resolve()), "commit": git_commit(p)} for p in packages],
        "arm": args.arm,
        "requested_level": args.level,
        "level": level,
        "levels": {"L0": {"checks": [c.as_dict() for c in l0]}, "L1": None, "L2": None},
        "renders": renders,
        "overrides": overrides,
        "work": str(work),
        "workspace": str(workspace),
    }
    path = write_report(work, payload)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, args.report)
    reached = -1 if level == "none" else int(level[1:])
    return 0 if reached >= args.level else 1


def _package_name(path: Path) -> Optional[str]:
    try:
        from dora_moveit.description.package import load_package
        return load_package(path).name
    except Exception:  # the manifest check reports why
        return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="run.py", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="run the conformance checks up to --level")
    c.add_argument("--package", action="append", required=True, metavar="DIR", help="a package root (repeatable)")
    c.add_argument("--arm", required=True, help="the arm to check (a name in a package's provides.arms)")
    c.add_argument("--level", type=int, choices=(0, 1, 2), default=0)
    c.add_argument("--workspace", required=True, metavar="DIR")
    c.add_argument("--work", metavar="DIR", help="default <workspace>/conformance/<arm>")
    c.add_argument("--report", metavar="FILE", help="also copy report.json here")
    c.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", dest="overrides",
                   help="override a contract default, as arm_l1/run.py --set")
    args = p.parse_args(argv)
    try:
        return cmd_check(args)
    except UsageError as exc:
        print(f"run.py: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
