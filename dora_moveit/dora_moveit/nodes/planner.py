"""Entry point for the planner node: python -m dora_moveit.nodes.planner

PLANNER_TYPE selects the backend: "simple" (default) or "ompl".
"""

import os

_VALID = ("simple", "ompl")


def main() -> None:
    kind = os.environ.get("PLANNER_TYPE", "simple").lower()
    if kind == "simple":
        from dora_moveit.motion_planner.planner_simple_op import main as _main
    elif kind == "ompl":
        from dora_moveit.motion_planner.planner_ompl_with_collision_op import (
            main as _main,
        )
    else:
        raise ValueError(
            f"PLANNER_TYPE={kind!r} is not valid; use one of: simple, ompl"
        )
    _main()


if __name__ == "__main__":
    main()
