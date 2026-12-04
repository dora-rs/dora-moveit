"""Entry point for the arm_gate node: python -m dora_moveit.nodes.arm_gate"""


def main() -> None:
    from dora_moveit.safety.arm_gate import main as _main

    _main()


if __name__ == "__main__":
    main()
