"""Conformance checks of an arm package (docs/INTEGRATION.md, docs/CONFORMANCE.md).

    dora-moveit-check check --package DIR [--package DIR ...] --arm ARM --level 0|1|2
                                          --workspace DIR [--work DIR] [--report FILE] [--set NAME=VALUE ...]

Prints one line ``<PASS|FAIL|SKIP> <id> <detail>`` per check and ``level: L<n>`` (``none`` when not even L0 is
reached); the report is ``<work>/report.json`` (``--work`` defaults to ``<workspace>/conformance/<arm>``).
Exit 0: the requested level was reached; 1: it was not; 2: usage error (also: dora not found for L1 or L2);
130: interrupted (Ctrl-C).

Every level up to ``--level`` runs, whatever the one below gave (more to read when something fails); the level
reached is the last of an unbroken run of levels with every check PASS.

- L0: static checks, no dora (``arm_check/static_checks.py``).
- L1: the L1 runner (``arm_l1/run.py``, ``python -m dora_moveit.conformance.arm_l1.run``) against the arm's ``kind: fake`` adapter (its ``path`` or ``module``, ``args``,
  ``env`` and ``mode``), in ``<work>/L1``; its report goes verbatim under ``levels.L1``. It counts as PASS when no
  check FAILs (a check of the other mode is SKIP). An adapter that declares a gripper (``end_effector``)
  also gets the end effector checks. No fake adapter: L1 is one SKIP with the reason.
- L2: the arm's ``kind: sim`` adapter, the core backbone and the core's L2 app in one dataflow
  (``arm_l2/suite.py``), in ``<work>/L2``; six checks. No sim adapter, or a trajectory-mode one: six SKIPs.

``--set`` overrides a contract default for both: L1 judges with it (as the runner does); L2's executor gets the ones it
reads and L2 judges with it. Both judge with the contract defaults + ``--set`` only: an adapter's own
``tolerances`` go into the executor's env, never into a judge.

``static.core_untouched`` compares the core (its checkout, or the installed packages' files) before L0 and after the last level, so it covers the dora runs
of L1 and L2 too. An unexpected error inside L1 or L2 makes that level FAIL with the error as detail; the report
is still written.

    dora-moveit-check arm-api --package DIR [--package DIR ...] --arm ARM --workspace DIR [--work DIR]
                              [--operator-port N] [--app-port N]

runs the arm command interface (the ``arm_command`` app, ``builtin:arm_command``, added when not given) end to end:
on the arm's sim adapter with both ports on, then on a fake adapter with the app port off (``arm_api/suite.py``).
It is separate from the levels. Prints one line ``<PASS|FAIL|SKIP> <id> <detail>`` per check, then ``arm_api: PASS``
(no check FAILs and at least one motion check ran) or ``arm_api: FAIL`` (when every motion check is SKIP, a line
``no motion check ran: ...`` comes first); exit 0 / 1, 2 for a usage error or dora not found, 130 interrupted. The
report is ``<work>/arm_api/report.json`` (``--work`` defaults to ``<workspace>/conformance/<arm>``); ports not given
are free loopback ports.

    dora-moveit-check arm-exec --package DIR [--package DIR ...] --arm ARM --workspace DIR
                               --health-ttl-ns N --lease-ttl-ns N [--port N] [--operator-port N]

runs arm-exec/2 (docs/ARM_EXEC.md) end to end on the arm's fake adapter: ``arm_command`` in managed mode, driven over
the wire as a gateway would (``arm_exec/suite.py``), every reply checked against the packaged schema. The two TTLs
are written into the ``ARM_EXEC_CONFIG`` the suite makes and have no default (they are the operator's safety
values; pass synthetic ones). Prints one line ``<PASS|FAIL|SKIP> <id> <detail>`` per step, then ``arm_exec: PASS``
(no FAIL, at least one step ran) or ``arm_exec: FAIL``; exit 0 / 1, 2 for a usage error or dora not found, 130
interrupted. The report is ``<workspace>/conformance/<arm>/arm_exec/report.json``; ports not given are free loopback
ports.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import shlex
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from dora_moveit.conformance.arm_api.checks import MOTION_IDS  # noqa: E402
from dora_moveit.conformance.arm_api.suite import run_arm_api  # noqa: E402
from dora_moveit.conformance.arm_check.report import Check, level_of, write_report  # noqa: E402
from dora_moveit.conformance.arm_exec.checks import MIN_TTL_NS, STEP_IDS  # noqa: E402
from dora_moveit.conformance.arm_exec.suite import run_arm_exec  # noqa: E402
from dora_moveit.conformance.arm_check.static_checks import CoreSnapshot, core_untouched, run_static_detailed  # noqa: E402
from dora_moveit.conformance.arm_l1.run import UsageError as L1UsageError  # noqa: E402
from dora_moveit.conformance.arm_l1.run import run_l1  # noqa: E402
from dora_moveit.conformance.arm_l2.checks import L2_IDS  # noqa: E402
from dora_moveit.conformance.arm_l2.suite import run_l2  # noqa: E402
from dora_moveit.controller.messages import DEFAULTS, ContractDefaults  # noqa: E402
from dora_moveit.description.package import (  # noqa: E402
    Adapter, Package, PackageError, load_package, resolve_package_arg)
from dora_moveit.identity import core_identity, package_commit  # noqa: E402
from dora_moveit.render.render import RenderError, _Expander  # noqa: E402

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
        if not math.isfinite(out[name]) or out[name] <= 0:
            raise UsageError(f"--set {item!r}: the value must be a finite number above 0")
    return out


def _say(check: Check) -> None:
    print(f"{check.status} {check.id} {check.detail}".rstrip(), flush=True)


def _expand(text: str, pkg: Package, adapter: Adapter, workspace: Path, flow_dir: Path, where: str) -> str:
    """The renderer's placeholders (``render._Expander``) in an adapter's ``args`` and ``env``, for L1, which runs
    the adapter without the renderer."""
    try:
        return _Expander(workspace, flow_dir, adapter.model)(text, pkg, pkg.root / "dora_moveit_package.yaml",
                                                             f"provides.adapters.{adapter.name}.{where}")
    except RenderError as exc:
        raise UsageError(f"L1: {exc}") from None


def _fake_adapter(packages: Sequence[Path], arm: str):
    """``(package, adapter)`` of the arm's first ``kind: fake`` adapter, or ``(None, why not)``."""
    try:
        loaded = [load_package(Path(p)) for p in packages]
    except Exception as exc:  # noqa: BLE001 - static.manifest reports why
        return None, f"the packages did not load ({str(exc).splitlines()[0]})"
    fakes = [(p, a) for p in loaded for a in p.adapters.values() if a.arm == arm and a.kind == "fake"]
    if not fakes:
        return None, f"arm {arm!r} declares no fake adapter (kind: fake); L1 runs against it"
    return fakes[0], ""


def run_level1(packages: Sequence[Path], arm: str, workspace: Path, work: Path,
               overrides: Dict[str, float]) -> Tuple[dict, List[Check]]:
    """``(levels.L1, checks for the level)``: the L1 runner's report verbatim, or a SKIP without a fake adapter."""
    found, why = _fake_adapter(packages, arm)
    if found is None:
        return {"skipped": why, "checks": [{"id": "L1", "status": "SKIP", "detail": why}]}, [Check("L1", "SKIP", why)]
    pkg, adapter = found
    flow_dir = work / "L1"
    args = _expand(adapter.args, pkg, adapter, workspace, flow_dir, "args")
    if adapter.module is not None:
        command = shlex.join([sys.executable, "-m", adapter.module]) + (f" {args}" if args else "")
    else:
        command = shlex.quote(str(adapter.path)) + (f" {args}" if args else "")
    env = {k: _expand(v, pkg, adapter, workspace, flow_dir, f"env.{k}") for k, v in adapter.env.items()}
    print(f"  L1: {adapter.name} ({adapter.mode}): {command}", flush=True)
    d = dataclasses.replace(DEFAULTS, **overrides)
    try:
        # lossless_probe: L1 runs only against the arm's kind: fake adapter, never hardware (arm_l1.run)
        report = run_l1(command, adapter.mode, pkg.provides_arms[arm], flow_dir, env=env, d=d,
                        log=lambda s: print(f"  L1: {s.strip()}", flush=True), end_effector=adapter.end_effector,
                        lossless_probe=True)
    except L1UsageError as exc:
        raise UsageError(f"L1: {exc}") from None
    report = {"package_adapter": adapter.name, **report}
    status = "FAIL" if report["failed"] else "PASS"
    return report, [Check("L1", status, report["level"])]


def cmd_check(args: argparse.Namespace) -> int:
    overrides = parse_overrides(args.overrides)
    workspace = Path(args.workspace).resolve()
    work = Path(args.work).resolve() if args.work else workspace / "conformance" / args.arm
    packages: List[Path] = [resolve_package_arg(p) for p in args.package]

    # static.core_untouched covers the whole run: L0, and the dora runs of L1 and L2 (incl. the core's L2 app)
    core_before = CoreSnapshot.of_core()
    l0, renders = run_static_detailed(packages, args.arm, workspace, None, overrides, core_check=False)
    for c in l0:
        _say(c)
    by_level: Dict[int, List[Check]] = {0: l0}
    l1_report = l2_report = None
    if args.level >= 1:
        try:
            l1_report, by_level[1] = run_level1(packages, args.arm, workspace, work, overrides)
        except (UsageError, L1UsageError, KeyboardInterrupt):
            raise
        except Exception as exc:  # noqa: BLE001 - reported as the level's FAIL, the report is still written
            why = f"L1 did not complete: {type(exc).__name__}: {exc}"
            l1_report = {"error": why, "failed": True, "checks": [{"id": "L1", "status": "FAIL", "detail": why}]}
            by_level[1] = [Check("L1", "FAIL", why)]
        for c in l1_report["checks"]:
            _say(Check(c["id"], c["status"], c["detail"]))
        if "level" in l1_report:
            print(f"L1: {l1_report['level']}", flush=True)
    if args.level >= 2:
        try:
            l2_report = run_l2(packages, args.arm, workspace, work, overrides, log=lambda s: print(s, flush=True))
        except L1UsageError as exc:
            raise UsageError(f"L2: {exc}") from None
        except (UsageError, KeyboardInterrupt):
            raise
        except Exception as exc:  # noqa: BLE001 - reported as the level's FAIL, the report is still written
            why = f"L2 did not complete: {type(exc).__name__}: {exc}"
            l2_report = {"error": why, "checks": [{"id": i, "status": "FAIL", "detail": why} for i in L2_IDS]}
        by_level[2] = [Check(c["id"], c["status"], c["detail"]) for c in l2_report["checks"]]
        for c in by_level[2]:
            _say(c)
        if l2_report.get("render_id"):
            renders[f"l2_{args.arm}"] = l2_report["render_id"]
    core_check = core_untouched(core_before, CoreSnapshot.of_core())
    l0.append(core_check)
    _say(core_check)
    level = level_of(by_level)
    print(f"level: {level}", flush=True)

    core = core_identity()
    payload = {
        "tool": "dora-moveit conformance check",
        "core_commit": core["commit"],
        "core_commit_source": core["commit_source"],
        "core_version": core["version"],
        "packages": [{"name": _package_name(p), "path": str(p.resolve()),
                      "commit": package_commit(p, core["commit"])} for p in packages],
        "arm": args.arm,
        "requested_level": args.level,
        "level": level,
        "levels": {"L0": {"checks": [c.as_dict() for c in l0]}, "L1": l1_report, "L2": l2_report},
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


def cmd_arm_api(args: argparse.Namespace) -> int:
    for flag, port in (("--operator-port", args.operator_port), ("--app-port", args.app_port)):
        if port is not None and not 0 < port <= 65535:
            raise UsageError(f"{flag} {port}: expected a port in 1-65535")
    if args.operator_port is not None and args.operator_port == args.app_port:
        raise UsageError(f"--operator-port and --app-port are both {args.app_port}; they must differ")
    workspace = Path(args.workspace).resolve()
    work = Path(args.work).resolve() if args.work else workspace / "conformance" / args.arm
    packages: List[Path] = [resolve_package_arg(p) for p in args.package]
    try:
        report = run_arm_api(packages, args.arm, workspace, work, args.operator_port, args.app_port,
                             log=lambda s: print(s, flush=True))
    except L1UsageError as exc:
        raise UsageError(f"arm-api: {exc}") from None
    for c in report["checks"]:
        _say(Check(c["id"], c["status"], c["detail"]))
    failed = any(c["status"] == "FAIL" for c in report["checks"])
    if not any(c["id"] in MOTION_IDS and c["status"] != "SKIP" for c in report["checks"]):
        print(f"no motion check ran: all {len(MOTION_IDS)} are SKIP, so the arm command interface was not tried "
              f"on this arm", flush=True)
        failed = True
    print(f"arm_api: {'FAIL' if failed else 'PASS'}", flush=True)
    return 1 if failed else 0


U64_MAX = 18446744073709551615


def _ttl_ns(flag: str, text: str) -> int:
    """A TTL from the command line: a whole number of nanoseconds, at least ``MIN_TTL_NS`` (the suite keeps health
    and leases alive over a 50 ms tick); there is no default."""
    if not (text.isascii() and text.isdigit()) or int(text) > U64_MAX:
        raise UsageError(f"{flag} {text!r}: expected a whole number of nanoseconds")
    value = int(text)
    if value < MIN_TTL_NS:
        raise UsageError(f"{flag} {value}: the suite needs at least {MIN_TTL_NS} ns (it renews and pulses several "
                         f"times per TTL over a 50 ms tick)")
    return value


def cmd_arm_exec(args: argparse.Namespace) -> int:
    for flag, port in (("--port", args.port), ("--operator-port", args.operator_port)):
        if port is not None and not 0 < port <= 65535:
            raise UsageError(f"{flag} {port}: expected a port in 1-65535")
    if args.port is not None and args.port == args.operator_port:
        raise UsageError(f"--port and --operator-port are both {args.port}; they must differ")
    health = _ttl_ns("--health-ttl-ns", args.health_ttl_ns)
    lease = _ttl_ns("--lease-ttl-ns", args.lease_ttl_ns)
    workspace = Path(args.workspace).resolve()
    work = workspace / "conformance" / args.arm
    packages: List[Path] = [resolve_package_arg(p) for p in args.package]
    try:
        report = run_arm_exec(packages, args.arm, workspace, work, args.port, args.operator_port, health, lease,
                              log=lambda s: print(s, flush=True))
    except L1UsageError as exc:
        raise UsageError(f"arm-exec: {exc}") from None
    for c in report["checks"]:
        _say(Check(c["id"], c["status"], c["detail"]))
    failed = any(c["status"] == "FAIL" for c in report["checks"])
    if not any(c["id"] in STEP_IDS and c["status"] != "SKIP" for c in report["checks"]):
        print(f"no step ran: all {len(STEP_IDS)} are SKIP, so arm-exec/2 was not tried on this arm", flush=True)
        failed = True
    print(f"arm_exec: {'FAIL' if failed else 'PASS'}", flush=True)
    return 1 if failed else 0


def _package_name(path: Path) -> Optional[str]:
    try:
        from dora_moveit.description.package import load_package
        return load_package(path).name
    except Exception:  # the manifest check reports why
        return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="dora-moveit-check", description=__doc__.split("\n\n")[0])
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
    a = sub.add_parser("arm-api", help="run the arm command interface end to end on the arm's sim and fake adapters")
    a.add_argument("--package", action="append", required=True, metavar="DIR",
                   help="a package root or builtin:<name> (repeatable); builtin:arm_command is added when absent")
    a.add_argument("--arm", required=True, help="the arm to check (a name in a package's provides.arms)")
    a.add_argument("--workspace", required=True, metavar="DIR")
    a.add_argument("--work", metavar="DIR", help="default <workspace>/conformance/<arm>")
    a.add_argument("--operator-port", type=int, metavar="N", help="default: a free loopback port")
    a.add_argument("--app-port", type=int, metavar="N", help="default: a free loopback port")
    x = sub.add_parser("arm-exec", help="run arm-exec/2 end to end on the arm's fake adapter (arm_command in managed "
                                        "mode)")
    x.add_argument("--package", action="append", required=True, metavar="DIR",
                   help="a package root or builtin:<name> (repeatable); builtin:arm_command is added when absent")
    x.add_argument("--arm", required=True, help="the arm to check (a name in a package's provides.arms)")
    x.add_argument("--workspace", required=True, metavar="DIR")
    x.add_argument("--health-ttl-ns", required=True, metavar="N",
                   help="health_max_ttl_ns of the config (no default: pass a synthetic value)")
    x.add_argument("--lease-ttl-ns", required=True, metavar="N",
                   help="lease_max_ttl_ns of the config (no default: pass a synthetic value)")
    x.add_argument("--port", type=int, metavar="N", help="the arm-exec/2 port; default: a free loopback port")
    x.add_argument("--operator-port", type=int, metavar="N", help="default: a free loopback port")
    args = p.parse_args(argv)
    commands = {"arm-api": cmd_arm_api, "arm-exec": cmd_arm_exec, "check": cmd_check}
    try:
        return commands[args.command](args)
    except (UsageError, PackageError) as exc:
        print(f"dora-moveit-check: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("dora-moveit-check: interrupted: the running dataflow was stopped, no report written", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
