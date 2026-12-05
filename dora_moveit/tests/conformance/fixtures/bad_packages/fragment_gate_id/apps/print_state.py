"""Reference arm package app: print the first ``arm_joint_state`` as one line, then exit.

Input: ``arm_joint_state`` (the adapter's, per docs/ARM_CONTROLLER_CONTRACT.md). Sends nothing, so it fits a
read-only flow (``backbone: none``) as well as a full one.
"""

from dora import Node

from dora_moveit.controller.messages import decode_state


def describe(value) -> str:
    state = decode_state(value)
    parts = []
    for chain, c in state.chains.items():
        joints = " ".join(f"{n}={p:.3f}" for n, p in zip(c.names, c.position))
        parts.append(f"{chain}: {joints}")
    return "arm_joint_state " + "; ".join(parts)


def main() -> None:
    node = Node()
    for event in node:
        if event["type"] == "INPUT" and event["id"] == "arm_joint_state":
            print(describe(event["value"]), flush=True)
            return
        if event["type"] == "STOP":
            return


if __name__ == "__main__":
    main()
