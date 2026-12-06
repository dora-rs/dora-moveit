"""Gate and executor together (fake clock, no dora): motion held back by the gate must not resume mid-path.

Reproduces the A2 final review's C1: a trajectory reaches the executor while the gate holds for a stop (or an
estop is latched). Before the fix the executor kept advancing its path time while every setpoint was dropped, and
the first setpoint through after the hold was far along the path (0.42 rad from the measured arm). Now the gate
halts the executor when it drops held-back motion, so the execution ends ``stopped`` and nothing follows the hold.
"""

from pathlib import Path
from dora_moveit.conformance import REF_ARM_PACKAGE

import numpy as np

from dora_moveit.controller.messages import Ack, ArmStatus, ChainState, EstopState, JointState
from dora_moveit.description.arm import load_arm_description
from dora_moveit.safety.arm_gate import ArmGate
from dora_moveit.trajectory_execution.trajectory_executor import ExecutorConfig, TrajectoryExecutor

REF = REF_ARM_PACKAGE / "arms" / "ref_arm.arm.yaml"
Q0 = np.array([0.3, -0.4, 0.6, 0.0])   # ref arm "home"
Q1 = np.array([0.0, 0.5, -0.5, 1.0])   # ref arm "ready"
EXEC_DT = 0.02
GATE_DT = 0.05
STEP_LIMIT = 0.05  # rad: a forwarded setpoint may be at most this far from the measured arm


def _status(stop=None, estop=None, release=None):
    return ArmStatus(0.0, "1.0", "setpoint", None, True, estop, stop, release, None, None)


class Rig:
    """Executor -> gate -> (adapter stand-in: the arm is wherever the last forwarded setpoint put it).

    Messages between the gate and the executor arrive one executor tick later, as over dora.
    """

    def __init__(self):
        desc = load_arm_description(REF)
        cfg = ExecutorConfig.from_env({})
        self.ex = TrajectoryExecutor.from_description(desc, cfg)
        lower = {c.name: np.array([j.lower for j in c.joints]) for c in desc.chains}
        upper = {c.name: np.array([j.upper for j in c.joints]) for c in desc.chains}
        self.gate = ArmGate("local", dict(self.ex.spec), lower, upper)
        self.q = Q0.copy()
        self.forwarded = []  # (t, setpoint position, measured position when forwarded)
        self.to_executor = []  # gate outputs for the executor, delivered next step
        self.t = 0.0
        self.halts = []

    def _state(self):
        names = self.ex.spec["main"]
        return JointState(0.0, {"main": ChainState(names, tuple(float(v) for v in self.q), None)})

    def route(self, out):
        for port, msg in out:
            if port == "joint_setpoint":
                q = np.array(msg.chains["main"].position)
                self.forwarded.append((self.t, q, self.q.copy()))
                self.q = q  # the arm follows
            elif port == "halt":
                self.halts.append((self.t, msg["reason"]))
                self.to_executor.append(msg)

    def step(self):
        for msg in self.to_executor:
            self.ex.on_halt(msg["reason"], self.t, msg.get("cancel_through"))
        self.to_executor = []
        self.ex.on_state(self._state(), self.t)
        for port, msg in self.ex.tick(self.t):
            if port == "setpoint_out":
                self.route(self.gate.on_setpoint(msg, self.t))
        if abs(self.t / GATE_DT - round(self.t / GATE_DT)) < 1e-6:
            self.route(self.gate.tick(self.t))
        self.t = round(self.t + EXEC_DT, 6)

    def run_until(self, t_end, events=None):
        events = dict(events or {})
        while self.t <= t_end + 1e-9:
            for when in [w for w in events if w <= self.t + 1e-9]:
                events.pop(when)(self)
            self.step()

    def trajectory(self, request_id=None):
        flat = np.concatenate([Q0, Q1]).astype(np.float32)
        self.ex.on_trajectory(flat, 2, 4, self.t, request_id)


def _assert_no_resume(rig):
    st = rig.ex.status()
    assert st["state"] == "stopped", st
    for t, q, measured in rig.forwarded:
        assert np.max(np.abs(q - measured)) < STEP_LIMIT, (t, q, measured)
    assert np.allclose(rig.q, Q0)  # nothing of the held-back path reached the arm


def test_trajectory_during_stop_hold_ends_stopped_adapter_confirms():
    rig = Rig()
    rig.run_until(4.0, {
        0.1: lambda r: r.route(r.gate.on_stop_request("s1", r.t)),
        0.15: lambda r: r.trajectory(),  # e.g. a go(wait=False) plan that was still in the planner
        0.6: lambda r: r.route(r.gate.on_arm_status(_status(stop=Ack("s1", "confirmed")), r.t)),
    })
    _assert_no_resume(rig)
    assert rig.ex.status()["reason"] == "stop_pending"
    assert rig.forwarded == []
    assert rig.halts and rig.halts[-1][1] == "stop_pending"


def test_trajectory_during_stop_hold_ends_stopped_adapter_silent():
    rig = Rig()  # the adapter never answers: the hold ends after stop_confirm_timeout_s + 0.5 s
    rig.run_until(5.0, {
        0.1: lambda r: r.route(r.gate.on_stop_request("s1", r.t)),
        0.15: lambda r: r.trajectory(),
    })
    _assert_no_resume(rig)
    assert rig.gate.last_drop in ("stop_pending", "stop_unanswered")


def test_trajectory_while_latched_ends_stopped_and_nothing_after_release():
    rig = Rig()
    rig.run_until(4.0, {
        0.1: lambda r: r.route(r.gate.on_estop_request("op", r.t)),
        0.12: lambda r: r.route(r.gate.on_arm_status(_status(estop=EstopState("op", "confirmed")), r.t)),
        0.15: lambda r: r.trajectory(),
        0.6: lambda r: r.route(r.gate.on_release_request("r1", r.t)),
        0.62: lambda r: r.route(r.gate.on_arm_status(_status(release=Ack("r1", "done")), r.t)),
    })
    assert not rig.gate.latched
    _assert_no_resume(rig)
    assert rig.ex.status()["reason"] == "estop_latched"


def test_motion_after_the_hold_runs_from_the_measured_position():
    rig = Rig()  # a new go() after the stop was answered starts from where the arm is and is followed
    rig.run_until(6.0, {
        0.1: lambda r: r.route(r.gate.on_stop_request("s1", r.t)),
        0.15: lambda r: r.trajectory(),
        0.6: lambda r: r.route(r.gate.on_arm_status(_status(stop=Ack("s1", "confirmed")), r.t)),
        0.8: lambda r: r.trajectory(),
    })
    st = rig.ex.status()
    assert st["state"] == "succeeded", st
    assert np.allclose(rig.q, Q1, atol=1e-3)
    assert all(np.max(np.abs(q - m)) < STEP_LIMIT for _, q, m in rig.forwarded)


def test_second_execution_inside_the_halt_window_is_halted_too():
    # stop, exec-1 at 0.14 s, exec-2 at 0.2 s, adapter confirms at 0.3 s. A global halt rate limit (0.2 s) once
    # left exec-2 un-halted: the hold ended and it continued mid-path, ending `succeeded` after a skipped prefix.
    rig = Rig()
    rig.run_until(0.25, {
        0.1: lambda r: r.route(r.gate.on_stop_request("s1", r.t)),
        0.14: lambda r: r.trajectory(),
        0.2: lambda r: r.trajectory(),
    })
    assert rig.gate.last_drop == "stop_pending"
    rig.run_until(4.0, {0.3: lambda r: r.route(r.gate.on_arm_status(_status(stop=Ack("s1", "confirmed")), r.t))})
    _assert_no_resume(rig)
    assert [t for t, r in rig.halts if r == "stop_pending" and t >= 0.2]  # exec-2 got its own halt


# ------------------------------------------------------------ cancel_through: a plan finishing after the stop

def _late_plans(t_late, t_new):
    """Request 5 (planned before the stop) arrives at ``t_late``, request 6 (after it) at ``t_new``."""
    seen = {}

    def late(r):
        r.trajectory(request_id=5)
        seen["after_5"] = dict(r.ex.status())

    def new(r):
        r.trajectory(request_id=6)
        seen["after_6"] = dict(r.ex.status())

    return {t_late: late, t_new: new}, seen


def test_late_plan_after_stop_never_runs():
    rig = Rig()
    events, seen = _late_plans(0.8, 1.0)
    rig.run_until(6.0, {
        0.1: lambda r: r.route(r.gate.on_stop_request("s1", r.t, cancel_through=5)),
        0.3: lambda r: r.route(r.gate.on_arm_status(_status(stop=Ack("s1", "confirmed")), r.t)),
        **events,
    })
    assert rig.halts[0][1] == "stop:s1"
    assert seen["after_5"]["execution_count"] == 0 and seen["after_5"]["state"] == "idle"  # not accepted
    assert seen["after_6"]["execution_count"] == 1 and seen["after_6"]["state"] == "accepted"
    assert rig.ex.status()["state"] == "succeeded" and np.allclose(rig.q, Q1, atol=1e-3)


def test_late_plan_after_estop_and_release_never_runs():
    rig = Rig()
    events, seen = _late_plans(0.8, 1.0)
    rig.run_until(6.0, {
        0.1: lambda r: r.route(r.gate.on_estop_request("op", r.t, cancel_through=5)),
        0.12: lambda r: r.route(r.gate.on_arm_status(_status(estop=EstopState("op", "confirmed")), r.t)),
        0.6: lambda r: r.route(r.gate.on_release_request("r1", r.t)),
        0.62: lambda r: r.route(r.gate.on_arm_status(_status(release=Ack("r1", "done")), r.t)),
        **events,
    })
    assert not rig.gate.latched
    assert seen["after_5"]["execution_count"] == 0 and seen["after_5"]["state"] == "idle"  # not accepted
    assert seen["after_6"]["execution_count"] == 1 and seen["after_6"]["state"] == "accepted"
    assert rig.ex.status()["state"] == "succeeded" and np.allclose(rig.q, Q1, atol=1e-3)
