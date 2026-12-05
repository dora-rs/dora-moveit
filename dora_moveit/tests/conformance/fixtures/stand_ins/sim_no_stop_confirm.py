"""Bad sim stand-in for the L2 selftest: a stop stays ``issued`` and is never ``confirmed``.

The reference setpoint stand-in (``dora_moveit.controller.reference_setpoint``) with its ``stop_never_confirmed``
fault: it moves and stops as a good adapter does, but its ``arm_status.stop`` never reaches ``confirmed``.
``L2.stop`` must FAIL: ``MoveGroup.stop()`` returns False. Replaces the sim adapter's node
(``arm_l2.suite.run_l2(sim_override=...)``); reads ``ROBOT_DESCRIPTION``.
"""

import os

from dora_moveit.controller import reference_setpoint as ref


def main() -> None:
    from dora import Node

    node = Node()
    ref.run(node, node.send_output, dict(os.environ, REF_FAULT="stop_never_confirmed"))


if __name__ == "__main__":
    main()
