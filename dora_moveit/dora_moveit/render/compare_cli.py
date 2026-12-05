"""Compare two dora dataflows by meaning (a hand-written one against a rendered one).

    python -m dora_moveit.render.compare_cli A.yml B.yml [--no-ignore-pinned-defaults]

One line per difference on stdout: ``<node id>: <field>: <a's value> != <b's value>``. Pinned defaults (a core
variable only the renderer writes, with the value the node uses anyway) are printed as ``pinned default: ...``
and do not count; ``--no-ignore-pinned-defaults`` makes them differences. Exit 0: no differences; 1: differences;
2: a file could not be read.
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from dora_moveit.render.compare import CompareError, compare


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="compare.py", description=__doc__.split("\n")[0])
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--no-ignore-pinned-defaults", action="store_true",
                   help="count variables only the renderer pins (at the node's default) as differences")
    args = p.parse_args(argv)
    try:
        result = compare(args.a, args.b, ignore_pinned_defaults=not args.no_ignore_pinned_defaults)
    except CompareError as exc:
        print(f"compare.py: {exc}".replace("\n", " "), file=sys.stderr)
        return 2
    for line in result.diffs:
        print(line)
    for line in result.pinned_defaults:
        print(f"pinned default: {line}")
    return 1 if result.diffs else 0


if __name__ == "__main__":
    sys.exit(main())
