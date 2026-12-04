"""Entry point for the trajectory_executor node: python -m dora_moveit.nodes.trajectory_executor"""


def main() -> None:
    from dora_moveit.trajectory_execution.trajectory_executor import main as _main

    _main()


if __name__ == "__main__":
    main()
