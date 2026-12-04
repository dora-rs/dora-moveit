"""Entry point for the planning_scene node: python -m dora_moveit.nodes.planning_scene"""


def main() -> None:
    from dora_moveit.motion_planner.planning_scene_op import main as _main

    _main()


if __name__ == "__main__":
    main()
