"""GripperCore: pure logic of an adapter's gripper."""

import pyarrow as pa
import pytest

from dora_moveit.controller.end_effector_core import GripperCore
from dora_moveit.controller.messages import EndEffectorCommand, encode


def _arrow(raw: bytes) -> pa.Array:
    return pa.array(list(raw), type=pa.uint8())


def _cmd(id, position, effort=None):
    return encode(EndEffectorCommand(id, position, effort))


def test_command_moves_then_reaches():
    g = GripperCore(0.5)
    g.on_command(_cmd("a", 1.0), 0.0, latched=False)
    assert g.status().state == "moving" and g.command() == 1.0
    g.on_measure(0.99, 0.5)
    assert g.status().state == "reached" and g.status().id == "a"


def test_close_on_object_is_blocked_and_holds():
    g = GripperCore(1.0)
    g.on_command(_cmd("c", 0.0), 0.0, latched=False)
    for k in range(10):
        g.on_measure(0.4, 0.1 * k)
    assert g.status().state == "blocked" and g.command() == pytest.approx(0.4)


def test_slow_progress_is_not_blocked():
    g = GripperCore(1.0)
    g.on_command(_cmd("c", 0.0), 0.0, latched=False)
    for k in range(10):
        g.on_measure(1.0 - 0.05 * k, 0.1 * k)
    assert g.status().state == "moving"


def test_refused_command_holds_where_it_is():
    g = GripperCore(0.5)
    g.on_command(_cmd("a", 1.0), 0.0, latched=False)
    g.on_measure(0.7, 0.1)
    g.on_command(_arrow(b'{"id": "b", "position": 1.5, "effort": null}'), 0.2, latched=False)
    s = g.status()
    assert (s.state, s.id, s.target, s.fault) == ("failed", "b", None, "end_effector_refused:out_of_range")
    assert g.command() == pytest.approx(0.7)


def test_non_finite_command_is_refused_with_its_id():
    g = GripperCore(0.5)
    g.on_command(_arrow(b'{"id":"n","position":NaN,"effort":null}'), 0.0, latched=False)
    s = g.status()
    assert (s.state, s.id, s.fault) == ("failed", "n", "end_effector_refused:not_finite")


def test_bad_effort_is_refused_whole():
    g = GripperCore(0.5)
    g.on_command(_arrow(b'{"id": "e", "position": 0.0, "effort": 2.0}'), 0.0, latched=False)
    assert g.status().fault == "end_effector_refused:out_of_range" and g.command() == pytest.approx(0.5)


def test_latched_command_is_refused():
    g = GripperCore(0.5)
    g.on_command(_cmd("a", 1.0), 0.0, latched=True)
    assert g.status().fault == "end_effector_refused:estop_latched" and g.command() == pytest.approx(0.5)


def test_stop_and_estop_end_a_moving_command_and_hold():
    for call, fault in (("on_stop", "stopped"), ("on_estop", "estop")):
        g = GripperCore(1.0)
        g.on_command(_cmd("c", 0.0), 0.0, latched=False)
        g.on_measure(0.6, 0.1)
        getattr(g, call)(0.15)
        s = g.status()
        assert (s.state, s.fault) == ("failed", fault) and g.command() == pytest.approx(0.6)


def test_stop_keeps_a_finished_state():
    g = GripperCore(0.5)
    g.on_command(_cmd("a", 1.0), 0.0, latched=False)
    g.on_measure(1.0, 0.1)
    g.on_stop(0.2)
    s = g.status()
    assert (s.state, s.fault) == ("reached", None)


def test_latest_command_wins():
    g = GripperCore(0.5)
    g.on_command(_cmd("a", 1.0), 0.0, latched=False)
    g.on_command(_cmd("b", 0.0), 0.1, latched=False)
    s = g.status()
    assert (s.id, s.target, s.state) == ("b", 0.0, "moving")


def test_hardware_fault():
    g = GripperCore(0.5)
    g.on_command(_cmd("a", 1.0), 0.0, latched=False)
    g.on_measure(0.6, 0.1)
    g.on_hardware_fault("over_temperature:gripper", 0.2)
    s = g.status()
    assert (s.state, s.fault) == ("failed", "over_temperature:gripper")
    assert g.command() == pytest.approx(0.6)


def test_effort_is_the_last_accepted():
    g = GripperCore(0.5)
    assert g.effort is None
    g.on_command(_cmd("a", 0.0, 0.3), 0.0, latched=False)
    assert g.effort == 0.3


def test_sparse_measurements_are_not_a_stall():
    # one measurement every 0.5 s: the stall window (0.3 s) holds a single sample, but the gripper moved
    g = GripperCore(1.0)
    g.on_command(_cmd("c", 0.0), 0.0, latched=False)
    for k, p in enumerate((0.8, 0.6, 0.4), start=1):
        g.on_measure(p, 0.5 * k)
        assert g.status().state == "moving", (k, p)
    g.on_measure(0.4, 2.0)  # no motion over a covered window: blocked
    assert g.status().state == "blocked" and g.command() == pytest.approx(0.4)


def test_dead_time_is_not_a_stall():
    # 20 Hz measurements; the gripper starts moving only 0.35 s after the command
    g = GripperCore(1.0)
    g.on_command(_cmd("c", 0.0), 0.0, latched=False)
    p = 1.0
    for k in range(1, 61):
        t = 0.05 * k
        if t > 0.35:
            p *= 0.75
        g.on_measure(p, t)
        assert g.status().state in ("moving", "reached"), (t, g.status().state)
    assert g.status().state == "reached"


def test_no_motion_at_all_is_blocked_after_the_start_grace():
    # closing on an object it already holds: never moves, blocked once START_GRACE_S has passed
    from dora_moveit.controller.end_effector_core import START_GRACE_S

    g = GripperCore(0.4)
    g.on_command(_cmd("c", 0.0), 0.0, latched=False)
    t = 0.0
    while t < START_GRACE_S - 0.06:
        t = round(t + 0.05, 6)
        g.on_measure(0.4, t)
        assert g.status().state == "moving", t
    for _ in range(3):
        t = round(t + 0.05, 6)
        g.on_measure(0.4, t)
    assert g.status().state == "blocked" and g.command() == pytest.approx(0.4)
