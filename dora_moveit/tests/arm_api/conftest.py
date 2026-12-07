"""Test support for the arm_command core: a fake MoveGroup (``FakeDriver``) and request helpers."""

import json

import pytest

from dora_moveit.arm_api.server import ArmCommandConfig, ArmCommandState, handle, note_input
from dora_moveit.description.arm import load_arm_description

from ..conftest import REF_ARM_DESCRIPTION

HOME = [0.3, -0.4, 0.6, 0.0]
GRIPPER_REPORT = {"kind": "gripper", "position": 1.0, "target": 1.0, "id": None, "state": "idle", "fault": None}


class FakeDriver:
    """Stands in for MoveGroup's non-blocking surface. Every call is recorded in ``calls`` as
    ``(name, args, kwargs)``; answers come from the scripted attributes; a method named in ``raise_on`` raises
    RuntimeError (after it was recorded)."""

    def __init__(self, joints=None):
        self.calls = []
        self.plan_answer = None  # plan_result()
        self.exec_answer = None  # execution_result()
        self.relative = None  # the CartesianPath plan_relative_path() returns
        self.gripper = None  # gripper_state()
        self.gripper_answers = {}  # request id -> gripper_result()
        self.gate = None  # gate_status()
        self.joints = list(HOME if joints is None else joints)  # get_current_joint_values()
        self.send_gripper_error = None  # set: send_gripper() refuses with this last_error
        self.raise_on = set()
        self.last_error = ""
        self.stops = []  # the ``id`` of every stop() that was sent, in order (None: no id given; a raise is not sent)
        self._grips = 0

    def _call(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))
        if name in self.raise_on:
            raise RuntimeError(f"{name} failed (scripted)")

    def begin_motion_async(self, *args, **kwargs):
        self._call("begin_motion_async", *args, **kwargs)

    def set_pose_target(self, *args, **kwargs):
        self._call("set_pose_target", *args, **kwargs)

    def plan_result(self):
        self._call("plan_result")
        return self.plan_answer

    def plan_relative_path(self, *args, **kwargs):
        self._call("plan_relative_path", *args, **kwargs)
        return self.relative

    def execute(self, *args, **kwargs):
        self._call("execute", *args, **kwargs)
        trajectory = args[0] if args else kwargs.get("trajectory")
        return bool(trajectory)

    def execution_result(self):
        self._call("execution_result")
        return self.exec_answer

    def stop(self, *args, **kwargs):
        self._call("stop", *args, **kwargs)
        self.stops.append(kwargs.get("id"))
        return True

    def estop(self, *args, **kwargs):
        self._call("estop", *args, **kwargs)

    def release(self, *args, **kwargs):
        self._call("release", *args, **kwargs)
        return True

    def send_gripper(self, *args, **kwargs):
        self._call("send_gripper", *args, **kwargs)
        if self.send_gripper_error is not None:
            self.last_error = self.send_gripper_error
            return None
        self._grips += 1
        return f"g{self._grips}"

    def gripper_result(self, *args, **kwargs):
        self._call("gripper_result", *args, **kwargs)
        rid = args[0] if args else kwargs.get("rid")
        return self.gripper_answers.get(rid)

    def gripper_state(self):
        self._call("gripper_state")
        return self.gripper

    def gate_status(self):
        self._call("gate_status")
        return self.gate

    def get_current_joint_values(self):
        self._call("get_current_joint_values")
        return list(self.joints)

    def handle_event(self, *args, **kwargs):
        self._call("handle_event", *args, **kwargs)


def make_state(config=ArmCommandConfig(), driver=None, description=None, **kwargs) -> ArmCommandState:
    """An ArmCommandState on the reference description (or ``description``) with a FakeDriver at ``home``."""
    desc = description if description is not None else load_arm_description(REF_ARM_DESCRIPTION)
    return ArmCommandState(config, driver if driver is not None else FakeDriver(), desc, **kwargs)


@pytest.fixture
def state(ref_arm_description_env):
    """Default config, no gripper, the real forward kinematics of the reference arm."""
    return make_state()


@pytest.fixture
def gripper_state_(ref_arm_description_env):
    """As ``state``, with a declared gripper that the adapter reports."""
    s = make_state(config=ArmCommandConfig(end_effector="gripper"))
    s.driver.gripper = dict(GRIPPER_REPORT)
    return s


def ask(state, port, now=0.0, **msg) -> dict:
    return handle(json.dumps(msg).encode("utf-8"), port, state, now)


def fresh_gate(state, now, latched=False, mode="local", adapter=None) -> dict:
    """A gate_status as the safety gate sends it (``ArmGate._status``), received at ``now``."""
    gate = {"stamp": 1000.0 + now, "mode": mode, "latched": latched, "latch_reason": "x" if latched else None,
            "dropped": 0, "last_drop": None, "adapter": adapter}
    state.driver.gate = gate
    note_input(state, "gate_status", now)
    return gate


def called(driver, name) -> list:
    return [c for c in driver.calls if c[0] == name]
