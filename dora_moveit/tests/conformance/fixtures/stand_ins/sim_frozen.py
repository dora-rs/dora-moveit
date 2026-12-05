"""Bad sim stand-in for the L2 selftest: reports state and status as a good adapter does, but the joints never move.

The reference setpoint stand-in (``dora_moveit.controller.reference_setpoint``) with its simulated arm frozen: the
contract state machine runs (setpoints are accepted and tracked, stops and estops confirmed at once, since the arm
is always still), ``arm_joint_state`` keeps reporting the start pose. ``L2.reach`` must FAIL: no go() can arrive.
Replaces the sim adapter's node (``arm_l2.suite.run_l2(sim_override=...)``); reads ``ROBOT_DESCRIPTION``.
"""

import os
import time

import numpy as np

from dora_moveit.controller import reference_setpoint as ref


class FrozenArm:
    """A ``SimArm`` stand-in that stays where it starts, whatever the target."""

    def __init__(self, arm):
        self.q = arm.q.copy()
        self.v = np.zeros_like(arm.v)

    def step(self, target, dt):
        return self.q.copy(), self.v.copy()


class Frozen(ref.StandIn):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.arms = {c: FrozenArm(a) for c, a in self.arms.items()}


def main() -> None:
    from dora import Node

    node = Node()
    ref.run_stand_in(Frozen, node, node.send_output, os.environ, time.monotonic, time.time)


if __name__ == "__main__":
    main()
