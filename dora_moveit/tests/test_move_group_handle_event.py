"""handle_event dispatches a single externally-pulled event to MoveGroup's handlers."""
from dora_moveit.workflow.move_group import MoveGroup

from .conftest import arm_state_event, zero_state


class FakeNode:
    def __init__(self, events):
        self._events = list(events)

    def next(self, timeout=0.1):
        return self._events.pop(0) if self._events else None


def test_handle_event_updates_joint_state(ref_arm_description_env):
    spec = ref_arm_description_env
    mg = MoveGroup("arm", node=FakeNode([arm_state_event(zero_state(spec))]))
    names = spec["main"]
    # Feed a fresh joint update directly (as the SPEC vendor node will, from its loop).
    mg.handle_event(arm_state_event({"main": {n: 0.1 * (i + 1) for i, n in enumerate(names)}}))
    expected = [round(0.1 * (i + 1), 3) for i in range(len(names))]
    assert [round(float(v), 3) for v in mg._current_joints] == expected


def test_handle_event_ignores_non_input_and_sets_stopped_on_stop(ref_arm_description_env):
    mg = MoveGroup("arm", node=FakeNode([arm_state_event(zero_state(ref_arm_description_env))]))
    assert mg.is_stopped is False
    mg.handle_event({"type": "STOP"})  # must not raise
    assert mg.is_stopped is True
