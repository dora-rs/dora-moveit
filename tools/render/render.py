"""Render a dora dataflow from robot packages (manifest 1.1); see README.md here and docs/INTEGRATION.md.

    python tools/render/render.py --package DIR [--package DIR ...] --workspace DIR --flow NAME [--set NAME=VALUE ...]
    python tools/render/render.py --package DIR ... --workspace DIR [--arm ARM] --adapter ADAPTER --app APP
                                  [--fragment NAME ...] [--planner simple|ompl] [--name NAME] [--set ...]
    python tools/render/render.py ... --check              # render in memory only, write nothing
    python tools/render/render.py --list --package DIR     # what the packages provide

Writes <workspace>/flows/<name>/<name>.gen.yml and render.json. Exit 0: written (or checked / listed);
2: package or argument error, one line on stderr; 1: the files could not be written.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

from dora_moveit.description.package import PackageError, load_package, resolve_package_arg
from dora_moveit.render.render import (
    FlowRequest,
    RenderError,
    find,
    render_flow,
    request_from_preset,
    write_rendered,
)

PROG = "render.py"


class UsageError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # one line on stderr, exit 2 (not argparse's usage block)
        raise UsageError(message)


def _parser() -> argparse.ArgumentParser:
    p = _Parser(prog=PROG, description="Render a dora dataflow from robot packages (manifest 1.1).")
    p.add_argument("--package", action="append", default=[], metavar="DIR", help="package root (repeatable)")
    p.add_argument("--workspace", metavar="DIR", help="output goes to DIR/flows/<name>/")
    p.add_argument("--flow", metavar="NAME", help="a preset from a package's provides.flows")
    p.add_argument("--arm", metavar="ARM", help="optional: the adapter must drive this arm")
    p.add_argument("--adapter", metavar="NAME")
    p.add_argument("--app", metavar="NAME")
    p.add_argument("--fragment", action="append", default=[], metavar="NAME", help="repeatable")
    p.add_argument("--planner", metavar="simple|ompl")
    p.add_argument("--name", metavar="NAME", help="flow name (default: the adapter's name)")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", dest="sets",
                   help="an app variable declared in the package (repeatable)")
    p.add_argument("--check", action="store_true", help="render in memory only, write nothing")
    p.add_argument("--list", action="store_true", help="list what the packages provide")
    return p


def _sets(pairs: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for pair in pairs:
        key, sep, val = pair.partition("=")
        if not sep or not key:
            raise UsageError(f"--set {pair}: expected NAME=VALUE")
        if key in out:
            raise UsageError(f"--set {key}: given twice")
        out[key] = val
    return out


def _list(packages) -> None:
    for pkg in packages:
        print(f"package {pkg.name} ({pkg.root}), manifest {pkg.manifest_version[0]}.{pkg.manifest_version[1]}")
        print(f"  arms:      {', '.join(sorted(pkg.provides_arms)) or '-'}")
        print("  adapters:  " + (", ".join(f"{n} ({a.arm}, {a.kind}{', ' + a.mode if a.mode else ''})"
                                           for n, a in sorted(pkg.adapters.items())) or "-"))
        print("  apps:      " + (", ".join(n + (f" (uses {', '.join(a.uses)})" if a.uses else "")
                                           for n, a in sorted(pkg.apps.items())) or "-"))
        print(f"  fragments: {', '.join(sorted(pkg.fragments)) or '-'}")
        flows = [f"{n} ({f.adapter} + {f.app}" + (", backbone none)" if f.backbone == "none" else ")")
                 for n, f in sorted(pkg.flows.items())]
        print(f"  flows:     {', '.join(flows) or '-'}")


def _request(args, packages) -> FlowRequest:
    sets = _sets(args.sets)
    if args.flow:
        clash = [o for o, v in (("--adapter", args.adapter), ("--app", args.app), ("--fragment", args.fragment),
                                ("--planner", args.planner), ("--name", args.name)) if v]
        if clash:
            raise UsageError(f"--flow: give either a preset or its fields, not both ({', '.join(clash)})")
        req = request_from_preset(packages, args.flow)
        req.set.update(sets)
    else:
        if not args.adapter or not args.app:
            raise UsageError("give --flow NAME, or --adapter and --app")
        _, adapter = find(packages, "adapter", args.adapter)
        # A read adapter observes only: its flow has no backbone (the same rule as a preset's backbone: none).
        req = FlowRequest(adapter=args.adapter, app=args.app, fragments=tuple(args.fragment), set=sets,
                          planner=args.planner or "simple", backbone="none" if adapter.kind == "read" else "full",
                          name=args.name)
    if args.arm:
        pkg, adapter = find(packages, "adapter", req.adapter)
        if adapter.arm != args.arm:
            raise UsageError(f"--arm {args.arm}: adapter {req.adapter!r} drives arm {adapter.arm!r}")
    return req


def main(argv: Optional[List[str]] = None) -> int:
    try:
        args = _parser().parse_args(argv)
        if not args.package:
            raise UsageError("--package: at least one package is needed")
        packages = [load_package(resolve_package_arg(p)) for p in args.package]
        if args.list:
            _list(packages)
            return 0
        if not args.workspace:
            raise UsageError("--workspace: required")
        req = _request(args, packages)
        rendered = render_flow(packages, req, Path(args.workspace))
    except UsageError as exc:
        print(f"{PROG}: {exc}".replace("\n", " "), file=sys.stderr)
        return 2
    except (PackageError, RenderError) as exc:
        print(str(exc).replace("\n", " "), file=sys.stderr)
        return 2
    if args.check:
        print(f"render id: {rendered.render_id}  flow: {rendered.name}  (checked, not written)")
        return 0
    try:
        out = write_rendered(rendered, Path(args.workspace))
    except OSError as exc:
        print(f"{PROG}: write: {exc}".replace("\n", " "), file=sys.stderr)
        return 1
    print(f"render id: {rendered.render_id}  wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
