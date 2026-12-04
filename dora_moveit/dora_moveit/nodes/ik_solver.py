"""Entry point for the ik_solver node: python -m dora_moveit.nodes.ik_solver"""


def main() -> None:
    from dora_moveit.ik_solver.ik_op import main as _main

    _main()


if __name__ == "__main__":
    main()
