"""MoveGroup must accept an injected dora node (so an external owner can share it)."""
from dora_moveit.workflow.move_group import MoveGroup

from .conftest import arm_state_event, zero_state


class FakeNode:
    """Minimal dora-node stand-in: yields one arm_joint_state event then None."""

    def __init__(self, events):
        self._events = list(events)

    def next(self, timeout=0.1):
        return self._events.pop(0) if self._events else None


def test_movegroup_accepts_injected_node_and_does_not_create_its_own(ref_arm_description_env):
    fake = FakeNode([arm_state_event(zero_state(ref_arm_description_env))])
    mg = MoveGroup("arm", node=fake)
    assert mg._node is fake  # used our node, not a freshly-created dora Node
    assert mg._current_joints is not None  # consumed the injected arm_joint_state
    assert len(mg._current_joints) == mg._num_joints
