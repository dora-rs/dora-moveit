"""The arm-exec/2 server on the fake MoveGroup of tests/arm_api, with explicit (fake) clocks.

One flow end to end (describe, health, revoke, evidence, rearm, dispatch, arrival, retire, cancel, lease, deadline),
then the dispatch check order (one test per step, every later step failing too), the arm_api result mapping, the
generic reply and the guarantees carried from Tasks 4 and 5. Every request a test sends is validated against
``ArmRequest`` and every reply against ``ArmReply`` and the value kind of its op.
"""

import ast
import itertools
import json
import logging

import pytest

from dora_moveit.arm_api.server import ArmCommandConfig, note_input
from dora_moveit.arm_exec import SCHEMA_PATH, VECTORS_PATH
from dora_moveit.arm_exec import records as records_module
from dora_moveit.arm_exec.codec import canonical, load_schema, parse_strict
from dora_moveit.arm_exec.config import ArmExecConfig
from dora_moveit.arm_exec.server import GENERIC_REPLY, ArmExecServer, api_error
from dora_moveit.controller.messages import (Ack, ArmStatus, ChainState, EndEffectorState, JointState, SourceStamp,
                                             encode)
from dora_moveit.workflow.cartesian import CartesianPath

from ..arm_api.conftest import GRIPPER_REPORT, called, fresh_gate, make_state

SCHEMA = load_schema(SCHEMA_PATH)

BOOT = "boot-test-0001"
INSTANCE = "0123abcd-backend-instance"  # arm_api's instance_id: the binding's backend_instance
INST8 = "0123abcd"
ADAPTER = "adapter-1"
TOKEN = "synthetic-token-0123456789"
HEALTH_MAX_TTL = 3_000_000_000  # synthetic test values, not recommendations
LEASE_MAX_TTL = 2_000_000_000
BUDGET = 10_000_000_000
WINDOW = 40_000_000
NAMES = ("j1", "j2", "j3", "j4")
HOME = [0.3, -0.4, 0.6, 0.0]
MID = [0.15, 0.05, 0.05, 0.5]
READY = [0.0, 0.5, -0.5, 1.0]
IDLE_EE = EndEffectorState("gripper", 1.0, None, None, "idle", None)

VALUE_KIND = {"describe": "Describe", "health": "EmptyParams", "dispatch": "MotionRecord", "lookup": "MotionRecord",
              "renew": "EmptyParams", "cancel": "MotionRecord", "retire": "FenceAck", "revoke": "FenceAck",
              "evidence": "StopEnvelope", "rearm": "RearmResult", "state": "StateValue"}
FENCE_KIND = {"retire": "FenceAckRetire", "revoke": "FenceAckRevoke"}


def named(name="ready", plan_only=False, budget=BUDGET, valid_until=None):
    m = {"kind": "arm_named", "name": name, "plan_only": plan_only, "budget_ns": str(budget)}
    if valid_until is not None:
        m["valid_until"] = valid_until
    return m


def grip(position, plan_only=False, effort=None, budget=BUDGET):
    return {"kind": "gripper", "position": position, "effort": effort, "plan_only": plan_only,
            "budget_ns": str(budget)}


def until(value_ns, domain=BOOT):
    return {"value_ns": str(value_ns), "uncertainty_ns": "0", "clock_domain": domain}


class Rig:
    """An ArmExecServer on the fake driver. ``t`` is arm_api's clock (s); ``now_ns`` the same instant in ns."""

    def __init__(self, gripper=True, max_pending=8, max_motions=32):
        self.resources = ["arm", "gripper"] if gripper else ["arm"]
        self.state = make_state(config=ArmCommandConfig(app_port=None, end_effector="gripper" if gripper else None,
                                                        managed=True), instance_id=INSTANCE)
        self.driver = self.state.driver
        if gripper:
            self.driver.gripper = dict(GRIPPER_REPORT)
        self.config = ArmExecConfig("arm-exec/2", 19990, TOKEN, "robot-1", list(self.resources), True, max_pending,
                                    max_motions, HEALTH_MAX_TTL, LEASE_MAX_TTL)
        self.t = 100.0
        self.clock_offset_ns = 0
        self.server = ArmExecServer(self.config, self.state, BOOT, clock_ns=self._clock)
        self.binding = {"robot_id": "robot-1", "boot_id": BOOT, "backend_instance": INSTANCE,
                        "resources": list(self.resources)}
        SCHEMA.validate("Binding", self.binding)
        self.ee = IDLE_EE if gripper else None
        self.epoch = 1
        self.gate_auto = True
        self.gate_latched = False
        self._seq = {}
        self._health_seq = 0
        self._ids = itertools.count(1)
        self.gate()

    # -- clocks and inputs

    @property
    def now_ns(self) -> int:
        return int(round(self.t * 1e9))

    def _clock(self) -> int:
        value = self.now_ns + self.clock_offset_ns
        self.driver.calls.append(("clock_ns", (value,), {}))
        return value

    def advance(self, dt: float) -> None:
        self.t += dt
        if self.gate_auto:
            self.gate()

    def gate(self, latched=None):
        if latched is not None:
            self.gate_latched = latched
        return fresh_gate(self.state, self.t, latched=self.gate_latched)

    def _next(self, port, inst):
        self._seq[(port, inst)] = self._seq.get((port, inst), 0) + 1
        return self._seq[(port, inst)]

    def joints(self, pos=HOME, inst=ADAPTER, stamped=True, boot=BOOT):
        src = SourceStamp(self._next("j", inst), self.now_ns, inst, boot) if stamped else None
        js = JointState(1.0, {"main": ChainState(NAMES, tuple(float(x) for x in pos), None)}, src)
        self.driver.joints = list(pos)
        note_input(self.state, "arm_joint_state", self.t)
        self.server.on_input("arm_joint_state", encode(js), self.now_ns)

    def status(self, stop=None, ee="default", inst=ADAPTER, stamped=True):
        src = SourceStamp(self._next("s", inst), self.now_ns, inst, BOOT) if stamped else None
        ee = self.ee if ee == "default" else ee
        st = ArmStatus(1.0, "1.2", "trajectory", None, True, None, stop, None, None, None, ee, src)
        self.server.on_input("arm_status", encode(st), self.now_ns)

    def streams(self):
        self.joints()
        self.status()

    def step(self, dt=0.0):
        if dt:
            self.advance(dt)
        self.server.step(self.t, self.now_ns)

    # -- requests

    def send(self, op, params, token=TOKEN):
        req = {"v": "arm-exec/2", "id": f"req-{next(self._ids)}", "token": token, "op": op, "params": params}
        SCHEMA.validate("ArmRequest", req)
        return self.server.handle(json.dumps(req).encode("utf-8"), self.t, self.now_ns)

    def ask(self, op, params, token=TOKEN) -> dict:
        out = self.send(op, params, token)
        assert out is not None, f"{op}: no reply"
        reply = parse_strict(out)
        SCHEMA.validate("ArmReply", reply)
        assert out == canonical(reply).encode("utf-8")
        if reply["ok"]:
            SCHEMA.validate(VALUE_KIND[op], reply["value"])
            if op in FENCE_KIND:
                SCHEMA.validate(FENCE_KIND[op], reply["value"])
        return reply

    def ok(self, op, params) -> dict:
        reply = self.ask(op, params)
        assert reply["ok"], reply
        return reply["value"]

    def err(self, op, params, code, detail=None) -> dict:
        reply = self.ask(op, params)
        assert not reply["ok"], reply
        error = reply["error"]
        assert error["code"] == code, error
        if detail is not None:
            assert error.get("detail") == detail, error
        return error

    # -- params

    def health(self, ttl=HEALTH_MAX_TTL):
        self._health_seq += 1
        p = {"binding": self.binding, "simulated": True, "sequence": str(self._health_seq),
             "issued_at_ns": str(self.now_ns), "valid_until_ns": str(self.now_ns + ttl)}
        return self.ok("health", p)

    def revoke_req(self, op="rv-1", rev=1, epoch=None):
        return {"binding": self.binding, "simulated": True, "operation_id": op,
                "control_epoch": str(self.epoch if epoch is None else epoch), "kind": "revoke",
                "stop_revision": str(rev)}

    def revoke(self, op="rv-1", rev=1, epoch=None):
        return self.ok("revoke", self.revoke_req(op, rev, epoch))

    def retire_req(self, op="rt-1", task_id="task-1", motion_id="m-1"):
        return {"binding": self.binding, "simulated": True, "operation_id": op, "control_epoch": str(self.epoch),
                "kind": "retire", "task_id": task_id, "motion_id": motion_id}

    def evidence_params(self, fence_seq, window=WINDOW):
        return {"binding": self.binding, "control_epoch": str(self.epoch), "after_fence_seq": str(fence_seq),
                "window_ns": str(window)}

    def rearm_params(self, fence, attempt_id="a-1", rev=1, new=None):
        new = self.epoch + 1 if new is None else new
        d = self.now_ns + 1_000_000_000
        attempt = {"binding": self.binding, "simulated": True, "attempt_id": attempt_id,
                   "expected_epoch": str(self.epoch), "new_epoch": str(new), "stop_revision": str(rev),
                   "reason": "synthetic rearm", "D_adapter": str(d), "D_relay": str(d + 1), "D_provider": str(d + 2)}
        return {"attempt": attempt, "fence": fence}

    def dispatch_params(self, motion, motion_id="m-1", task_id="task-1", resource=None, lease_ttl=LEASE_MAX_TTL,
                        binding=None):
        resource = resource or ("gripper" if motion["kind"] == "gripper" else "arm")
        p = {"binding": binding or self.binding, "control_epoch": str(self.epoch), "task_id": task_id,
             "motion_id": motion_id, "resource": resource, "motion": motion,
             "lease": {"sequence": "1", "valid_until_ns": str(self.now_ns + lease_ttl)}}
        SCHEMA.validate("DispatchParams", p)
        return p

    def renew_params(self, motion_id, sequence, ttl=LEASE_MAX_TTL, task_id="task-1"):
        return {"binding": self.binding, "control_epoch": str(self.epoch), "task_id": task_id,
                "motion_id": motion_id, "sequence": str(sequence), "valid_until_ns": str(self.now_ns + ttl)}

    def cancel_params(self, motion_id, task_id="task-1"):
        return {"binding": self.binding, "control_epoch": str(self.epoch), "task_id": task_id,
                "motion_id": motion_id}

    def lookup(self, motion_id) -> dict:
        return self.ok("lookup", {"motion_id": motion_id})

    # -- flows

    def confirm(self, fence, still=HOME, samples=3):
        """The adapter confirms the fence's stop, then a still joint window spanning WINDOW."""
        self.advance(0.01)
        self.status(stop=Ack(f"arm-exec:f{fence['fence_seq']}:{INST8}", "confirmed", self.now_ns))
        for _ in range(samples):
            self.advance(0.02)
            self.joints(still)

    def arm(self):
        """Health, revoke, stop evidence, rearm: the domain is armed at epoch + 1."""
        self.streams()
        self.health()
        fence = self.revoke(f"rv-arm-{self.epoch}", epoch=self.epoch)
        self.confirm(fence)
        self.ok("evidence", self.evidence_params(fence["fence_seq"]))
        result = self.ok("rearm", self.rearm_params(fence, attempt_id=f"a-{self.epoch}"))
        self.epoch = int(result["control_epoch"])
        return fence

    def run_to_succeeded(self, motion_id="m-1", target=READY):
        """An executed arm motion: plan, execute, arm_api SUCCEEDED, then the in-tolerance sample."""
        self.driver.plan_answer = (True, [HOME, MID, target], "")
        self.step(0.05)
        self.driver.exec_answer = True
        self.step(0.05)
        self.joints(target)
        self.step(0.02)
        return self.lookup(motion_id)


@pytest.fixture
def rig(ref_arm_description_env):
    return Rig()


@pytest.fixture
def arm_only(ref_arm_description_env):
    return Rig(gripper=False)


def stops(rig):
    return list(rig.driver.stops)


# =============================================================================
# describe, health, revoke, evidence, rearm
# =============================================================================


def test_describe_latched_epoch_1_and_capabilities_with_and_without_a_gripper(rig, arm_only):
    value = rig.ok("describe", {})
    assert (value["protocol"], value["control_epoch"], value["latched"]) == ("arm-exec/2", "1", True)
    assert value["binding"] == rig.binding and value["simulated"] is True and value["max_motions"] == 32
    assert value["capabilities"] == ["arm.motion/2", "arm.lease/2", "arm.fence/2", "arm.stop_evidence/2",
                                     "gripper.motion/2"]
    assert value["api_capabilities"] == rig.state.capabilities and value["restart_required"] is False
    assert arm_only.ok("describe", {})["capabilities"] == ["arm.motion/2", "arm.lease/2", "arm.fence/2",
                                                           "arm.stop_evidence/2"]


def test_describe_ready_needs_a_fresh_gate_and_fresh_stamped_streams(rig):
    assert rig.ok("describe", {})["ready"] is False  # no stamped stream yet
    rig.streams()
    assert rig.ok("describe", {})["ready"] is True
    rig.joints(stamped=False)
    assert rig.ok("describe", {})["ready"] is False  # the latest joint message is unstamped
    rig.joints()
    assert rig.ok("describe", {})["ready"] is True
    rig.t += 2.5  # streams and gate older than 2 s
    assert rig.ok("describe", {})["ready"] is False
    rig.gate()
    rig.streams()
    assert rig.ok("describe", {})["ready"] is True


def test_health_revoke_evidence_pending_then_positive_rearm_health(rig):
    rig.streams()
    assert rig.health() == {}
    fence = rig.revoke()
    assert fence["fence_seq"] == "1" and fence["ack_at_ns"] == str(rig.now_ns)
    assert stops(rig) == [f"arm-exec:f1:{INST8}"]
    rig.err("evidence", rig.evidence_params(1), "STOP_PENDING")  # no stop report yet
    rig.advance(0.01)
    rig.status(stop=Ack(f"arm-exec:f1:{INST8}", "issued", rig.now_ns))
    rig.err("evidence", rig.evidence_params(1), "STOP_PENDING")
    rig.confirm(fence)
    envelope = rig.ok("evidence", rig.evidence_params(1))
    assert envelope["fence"] == fence and set(envelope["roles"]) == {"system", "joint_motion", "gripper"}
    assert envelope["roles"]["system"]["stop_id"] == f"arm-exec:f1:{INST8}"
    assert envelope["roles"]["joint_motion"]["samples"] == "3"
    result = rig.ok("rearm", rig.rearm_params(fence))
    assert result == {"attempt_id": "a-1", "control_epoch": "2", "armed_at_ns": str(rig.now_ns)}
    rig.epoch = 2
    described = rig.ok("describe", {})
    assert (described["latched"], described["control_epoch"]) == (False, "2")
    assert rig.health() == {}


def test_health_scope_is_binding_and_simulated(rig):
    p = {"binding": dict(rig.binding, robot_id="robot-2"), "simulated": True, "sequence": "1",
         "issued_at_ns": str(rig.now_ns), "valid_until_ns": str(rig.now_ns + 1)}
    rig.err("health", p, "BACKEND_IDENTITY")
    p = {"binding": rig.binding, "simulated": True, "sequence": "1", "issued_at_ns": str(rig.now_ns),
         "valid_until_ns": str(rig.now_ns + HEALTH_MAX_TTL + 1)}
    rig.err("health", p, "REFUSED", "HEALTH")


def test_evidence_request_checks_not_found_superseded_and_window(rig):
    rig.arm()
    rig.err("evidence", rig.evidence_params(9), "NOT_FOUND")
    rig.revoke("rv-2", epoch=rig.epoch)  # fence 2 supersedes fence 1
    err = rig.err("evidence", rig.evidence_params(1), "FENCE_SUPERSEDED")
    assert err["superseded"]["current_operation_id"] == "rv-2" and err["superseded"]["current_fence_seq"] == "2"
    assert err["superseded"]["requested_operation_id"] == "rv-arm-1"
    rig.err("evidence", rig.evidence_params(2, window=30_000_000_001), "REFUSED", "bad_params")
    rig.err("evidence", rig.evidence_params(2, window=30_000_000_000), "STOP_PENDING")  # in range: the roles decide


def test_evidence_and_rearm_32_s_after_the_confirmation_are_positive(rig):
    """Ruling B22 (I1): the latest revoke's confirmed stop outlives the 30 s history. The adapter keeps re-sending the
    confirmed stop with its first stamp; the joint window is the samples inside the history."""
    rig.streams()
    fence = rig.revoke()
    stop = Ack(f"arm-exec:f1:{INST8}", "confirmed", rig.now_ns + 10_000_000)
    rig.advance(0.01)
    rig.status(stop=stop)
    for _ in range(64):  # 32 s of joint samples and statuses re-sending the stop, every 0.5 s
        rig.advance(0.5)
        rig.joints()
        rig.status(stop=stop)
        rig.step()
    assert rig.now_ns - stop.stamp_mono_ns >= 32_000_000_000
    rig.health()
    envelope = rig.ok("evidence", rig.evidence_params(1))
    assert envelope["roles"]["system"]["stop_changed_at"]["value_ns"] == str(stop.stamp_mono_ns)
    assert int(envelope["roles"]["joint_motion"]["window_start"]["value_ns"]) >= rig.now_ns - 30_000_000_000
    result = rig.ok("rearm", rig.rearm_params(fence))
    assert result["control_epoch"] == "2" and rig.ok("describe", {})["latched"] is False


def test_a_newer_revoke_releases_the_older_stop_report(rig):
    """Only the latest revoke's stop is pinned: an older fence's report goes with the history."""
    rig.streams()
    rig.revoke("rv-1")
    rig.advance(0.01)
    rig.status(stop=Ack(f"arm-exec:f1:{INST8}", "confirmed", rig.now_ns))
    assert f"arm-exec:f1:{INST8}" in rig.server.samples._stops
    rig.revoke("rv-2", rev=2)
    for _ in range(62):
        rig.advance(0.5)
        rig.joints()
        rig.status()
    assert f"arm-exec:f1:{INST8}" not in rig.server.samples._stops


def test_evidence_after_a_retire_of_a_plan_only_motion_has_no_fence_stop(rig):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(grip(0.5, plan_only=True)))  # SUCCEEDED at once
    ack = rig.ok("retire", rig.retire_req())
    assert stops(rig) == [f"arm-exec:f1:{INST8}"]  # no stop: nothing executed (settle stop too)
    rig.err("evidence", rig.evidence_params(ack["fence_seq"]), "BACKEND_UNCONFIRMED", "NO_FENCE_STOP")


def test_evidence_with_an_active_motion_is_motion_active(rig):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named()))
    rig.err("evidence", rig.evidence_params(1), "BACKEND_UNCONFIRMED", "MOTION_ACTIVE")


def test_evidence_after_a_status_of_another_instance_is_new_instance(rig):
    rig.streams()
    fence = rig.revoke()
    rig.confirm(fence)
    rig.status(inst="adapter-2")  # the newest status (the gripper role's sample) comes from another instance
    rig.err("evidence", rig.evidence_params(1), "BACKEND_UNCONFIRMED", "NEW_INSTANCE")


def test_adapter_restart_mid_window_is_new_instance_and_restart_required_stays(rig):
    """Review Focus 3: a new source_instance inside the evidence window is never a short positive."""
    rig.streams()
    rig.health()
    fence = rig.revoke()
    rig.confirm(fence, samples=1)
    rig.advance(0.02)
    rig.joints(inst="adapter-2")  # the adapter restarted inside the window
    rig.advance(0.02)
    rig.joints(inst="adapter-2")
    rig.err("evidence", rig.evidence_params(1), "BACKEND_UNCONFIRMED", "NEW_INSTANCE")
    assert rig.ok("describe", {})["restart_required"] is True
    for _ in range(3):
        rig.advance(0.02)
        rig.joints(inst="adapter-2")
        rig.status(inst="adapter-2")
    described = rig.ok("describe", {})
    assert described["restart_required"] is True and described["ready"] is False
    # positive ops answer NEW_INSTANCE for the life of the process
    rig.err("evidence", rig.evidence_params(1), "BACKEND_UNCONFIRMED", "NEW_INSTANCE")
    rig.err("rearm", rig.rearm_params(fence), "BACKEND_UNCONFIRMED", "NEW_INSTANCE")


# =============================================================================
# dispatch: plan only, executed, arrival
# =============================================================================


def test_dispatch_arm_named_plan_only_succeeds_without_measured(rig):
    rig.arm()
    rig.joints(stamped=False)  # plan only skips the stamp check
    rec = rig.ok("dispatch", rig.dispatch_params(named(plan_only=True)))
    assert (rec["phase"], rec["plan_only"], rec["executed"], rec["control_epoch"]) == ("ACTIVE", True, False, "2")
    assert called(rig.driver, "begin_motion_async")[-1][2] == {"joint_goal": READY, "execute": False}
    rig.driver.plan_answer = (True, [HOME, MID, READY], "")
    rig.step(0.05)
    rec = rig.lookup("m-1")
    assert (rec["phase"], rec["executed"], rec["plan_only"]) == ("SUCCEEDED", False, True)
    assert "measured" not in rec and rec["plan"]["final_joints"] == dict(zip(NAMES, READY))
    assert called(rig.driver, "execute") == []


def test_dispatch_executed_is_active_until_a_stamped_in_tolerance_sample_then_succeeded_with_measured(rig):
    rig.arm()
    rec = rig.ok("dispatch", rig.dispatch_params(named()))
    assert (rec["phase"], rec["executed"], rec["task_id"], rec["backend_instance"]) == \
        ("ACTIVE", False, "task-1", INSTANCE)
    rig.driver.plan_answer = (True, [HOME, MID, READY], "")
    rig.step(0.05)
    assert called(rig.driver, "execute")[-1][1][0] == [HOME, MID, READY]
    rig.driver.exec_answer = True
    rig.step(0.05)
    rec = rig.lookup("m-1")
    assert (rec["phase"], rec["executed"], rec["reason"]) == ("ACTIVE", True, "confirming") and "measured" not in rec
    rig.joints(READY, stamped=False)  # an unstamped sample proves nothing
    rig.step(0.01)
    assert rig.lookup("m-1")["phase"] == "ACTIVE"
    rig.joints([v + 0.005 for v in READY])
    rig.step(0.01)
    rec = rig.lookup("m-1")
    assert (rec["phase"], rec["executed"], rec["plan_only"]) == ("SUCCEEDED", True, False)
    measured = rec["measured"]
    assert measured["source_id"] == "arm_joint_state" and measured["tolerance_rad"] == 0.02
    assert measured["positions"] == pytest.approx(dict(zip(NAMES, [v + 0.005 for v in READY])))
    assert measured["sampled_at"]["clock_domain"] == BOOT
    SCHEMA.validate("Measured", measured)


def test_dispatch_out_of_tolerance_end_is_aborted_arrival_unconfirmed_after_half_a_second(rig):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named()))
    rig.driver.plan_answer = (True, [HOME, MID, READY], "")
    rig.step(0.05)
    rig.driver.exec_answer = True
    rig.step(0.05)  # arm_api SUCCEEDED: the confirmation window starts
    off = [READY[0] + 0.05] + READY[1:]
    for _ in range(4):
        rig.joints(off)
        rig.step(0.12)  # 0.48 s
    assert rig.lookup("m-1")["phase"] == "ACTIVE"
    rig.joints(off)
    rig.step(0.02)  # 0.5 s
    rec = rig.lookup("m-1")
    assert (rec["phase"], rec["reason"], rec["executed"]) == ("ABORTED", "arrival_unconfirmed", True)
    assert "measured" not in rec
    rig.joints(READY)
    rig.step(0.02)
    assert rig.lookup("m-1")["phase"] == "ABORTED"  # final


def test_arrival_needs_a_sample_stamped_at_or_after_the_dispatch(rig):
    rig.arm()
    rig.joints(READY)  # at the target before the dispatch
    rig.advance(0.01)
    rig.ok("dispatch", rig.dispatch_params(named()))
    rig.driver.plan_answer = (True, [HOME, READY], "")
    rig.step(0.05)
    rig.driver.exec_answer = True
    rig.step(0.05)  # arm_api SUCCEEDED: the confirmation window starts
    assert rig.lookup("m-1")["reason"] == "confirming"
    rig.step(0.5)
    assert rig.lookup("m-1")["reason"] == "arrival_unconfirmed"


def test_arm_api_failure_is_mirrored(rig):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named()))
    rig.driver.plan_answer = (False, None, "ik_no_solution")
    rig.step(0.05)
    rec = rig.lookup("m-1")
    assert (rec["phase"], rec["reason"]) == ("ABORTED", "ik_no_solution")


# =============================================================================
# gripper
# =============================================================================


def test_gripper_close_reached_with_the_gripper_measured_from_the_status_sample(rig):
    rig.arm()
    rec = rig.ok("dispatch", rig.dispatch_params(grip(0.0), motion_id="g-1"))
    assert (rec["resource"], rec["phase"], rec["executed"]) == ("gripper", "ACTIVE", True)
    assert called(rig.driver, "send_gripper")[-1][1] == (0.0, None)
    rig.driver.gripper_answers["g1"] = "reached"
    rig.step(0.05)
    assert rig.lookup("g-1")["phase"] == "ACTIVE"  # waits for the stamped status
    rig.status(ee=EndEffectorState("gripper", 0.03, 0.0, "g1", "reached", None))
    rig.step(0.01)
    rec = rig.lookup("g-1")
    assert (rec["phase"], rec["executed"]) == ("SUCCEEDED", True)
    measured = rec["measured"]
    assert (measured["outcome"], measured["position"], measured["source_id"]) == ("reached", 0.03, "arm_status")
    SCHEMA.validate("GripperMeasured", measured)


def test_gripper_without_a_matching_status_is_aborted_arrival_unconfirmed(rig):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(grip(0.0), motion_id="g-1"))
    rig.driver.gripper_answers["g1"] = "blocked"
    rig.step(0.05)
    rig.status(ee=EndEffectorState("gripper", 0.4, 0.0, "g1", "moving", None))
    rig.step(0.3)
    rig.status(ee=EndEffectorState("gripper", 0.4, 0.0, "other", "blocked", None))
    rig.step(0.21)
    rec = rig.lookup("g-1")
    assert (rec["phase"], rec["reason"]) == ("ABORTED", "arrival_unconfirmed")


@pytest.mark.parametrize("position", [1.0000001, -0.001])
def test_gripper_position_slightly_outside_0_1_is_reported_and_every_reply_stays_schema_valid(rig, position):
    """Ruling B21 (C1): a measured opening is reported as measured, never judged; lookup, the dispatch replay and
    state stay valid replies (``ask`` validates each against the schema)."""
    rig.arm()
    params = rig.dispatch_params(grip(1.0), motion_id="g-1")
    rig.ok("dispatch", params)
    rig.driver.gripper_answers["g1"] = "reached"
    rig.step(0.05)
    rig.status(ee=EndEffectorState("gripper", position, 1.0, "g1", "reached", None))
    rig.step(0.01)
    rec = rig.lookup("g-1")
    assert (rec["phase"], rec["measured"]["position"]) == ("SUCCEEDED", position)
    assert rig.ok("dispatch", params) == rec  # the B16 replay of the same record
    rig.driver.gripper = dict(GRIPPER_REPORT, position=position, target=position, id="g1", state="reached")
    rig.gate()
    gripper = rig.ok("state", {})["gripper"]
    assert (gripper["position"], gripper["target"]) == (position, position)


def test_gripper_plan_only_succeeds_at_once_and_sends_nothing(rig):
    rig.arm()
    rig.joints(stamped=False)  # plan only skips the stamp check
    rec = rig.ok("dispatch", rig.dispatch_params(grip(0.2, plan_only=True, effort=0.5), motion_id="g-1"))
    assert (rec["phase"], rec["executed"], rec["plan_only"]) == ("SUCCEEDED", False, True)
    assert "measured" not in rec and called(rig.driver, "send_gripper") == []
    rig.step(0.1)
    assert rig.lookup("g-1") == rec


@pytest.mark.parametrize("position,effort", [(1.5, None), (-0.1, None), (0.5, 1.5)])
def test_gripper_plan_only_out_of_range_is_bad_params(rig, position, effort):
    rig.arm()
    rig.err("dispatch", rig.dispatch_params(grip(position, plan_only=True, effort=effort)), "REFUSED", "bad_params")
    rig.err("lookup", {"motion_id": "m-1"}, "NOT_FOUND")


def test_gripper_plan_only_runs_the_gate_checks(rig):
    rig.arm()
    note_input(rig.state, "gate_status", rig.t - 3.0)
    rig.err("dispatch", rig.dispatch_params(grip(0.5, plan_only=True)), "GATE_UNKNOWN")
    rig.gate(latched=True)  # not yet seen by a tick: arm_api's check answers
    rig.err("dispatch", rig.dispatch_params(grip(0.5, plan_only=True)), "ESTOP_ACTIVE")
    rig.gate(latched=False)
    rig.ok("dispatch", rig.dispatch_params(grip(0.0), motion_id="g-1"))
    rig.err("dispatch", rig.dispatch_params(grip(0.5, plan_only=True), motion_id="g-2"), "BUSY")
    assert len(called(rig.driver, "send_gripper")) == 1


# =============================================================================
# retire, cancel, lease, deadline, health, gate
# =============================================================================


def test_retire_active_motion_answers_a_fence_ack_and_cancels_the_sibling_domain_stop(rig):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named(), motion_id="m-1"))
    rig.ok("dispatch", rig.dispatch_params(grip(0.0), motion_id="g-1", task_id="task-2"))
    ack = rig.ok("retire", rig.retire_req())
    assert ack["receipt"] == {"robot_id": "robot-1", "backend_instance": INSTANCE, "control_epoch": "2",
                              "resource": "arm", "task_id": "task-1", "motion_id": "m-1", "retired": True}
    assert stops(rig)[-1] == f"arm-exec:f2:{INST8}"
    assert (rig.lookup("m-1")["phase"], rig.lookup("m-1")["reason"]) == ("CANCELED", "retired")
    assert (rig.lookup("g-1")["phase"], rig.lookup("g-1")["reason"]) == ("CANCELED", "domain_stop")
    assert rig.ok("describe", {})["latched"] is False
    assert rig.ok("retire", rig.retire_req()) == ack  # a replay: the original ack, no second stop
    assert stops(rig)[-1] == f"arm-exec:f2:{INST8}" and len(stops(rig)) == 2


def _settle(rig, ack, still):
    """After a settle stop: STOP_PENDING until the adapter confirms it, then positive evidence on that stop."""
    rig.err("evidence", rig.evidence_params(ack["fence_seq"]), "STOP_PENDING")
    rig.confirm(ack, still=still)
    env = rig.ok("evidence", rig.evidence_params(ack["fence_seq"]))
    assert env["fence"] == ack and env["roles"]["system"]["stop_id"] == f"arm-exec:f{ack['fence_seq']}:{INST8}"
    return env


def test_retire_after_success_sends_a_settle_stop_and_its_evidence_is_ok_without_a_revoke(rig):
    """Settle stop: retiring an executed SUCCEEDED motion in an idle domain sends the retire's fence stop; the
    record stays SUCCEEDED with its measured; evidence is positive; no latch, no revoke, the epoch unchanged."""
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named()))
    done = rig.run_to_succeeded()
    assert (done["phase"], done["executed"]) == ("SUCCEEDED", True) and "measured" in done
    before = len(stops(rig))
    ack = rig.ok("retire", rig.retire_req())
    assert stops(rig)[before:] == [f"arm-exec:f2:{INST8}"]
    assert rig.lookup("m-1") == done
    assert rig.ok("retire", rig.retire_req()) == ack and len(stops(rig)) == before + 1  # a replay: no second stop
    _settle(rig, ack, READY)
    d = rig.ok("describe", {})
    assert (d["latched"], d["control_epoch"]) == (False, "2")
    assert rig.lookup("m-1") == done


def _executed_aborted(rig):
    rig.driver.plan_answer = (True, [HOME, MID, READY], "")
    rig.step(0.05)
    rig.driver.exec_answer = True
    rig.step(0.05)
    off = [READY[0] + 0.05] + READY[1:]
    for _ in range(6):
        rig.joints(off)
        rig.step(0.1)
    return off


def _executed_canceled(rig):
    rig.driver.plan_answer = (True, [HOME, MID, READY], "")
    rig.step(0.05)
    rig.ok("cancel", rig.cancel_params("m-1"))
    rig.joints(MID)
    rig.step(0.02)
    return MID


@pytest.mark.parametrize("end, phase", [(_executed_aborted, "ABORTED"), (_executed_canceled, "CANCELED")])
def test_retire_after_an_executed_abort_or_cancel_sends_a_settle_stop(rig, end, phase):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named()))
    where = end(rig)
    ended = rig.lookup("m-1")
    assert (ended["phase"], ended["executed"]) == (phase, True)
    before = len(stops(rig))
    ack = rig.ok("retire", rig.retire_req())
    assert stops(rig)[before:] == [f"arm-exec:f2:{INST8}"]
    _settle(rig, ack, where)
    assert rig.lookup("m-1") == ended and rig.ok("describe", {})["latched"] is False


def test_retire_of_an_ended_motion_while_a_sibling_is_active_sends_no_stop(rig):
    """The earlier answer stays when the stop domain is not idle: a stop would end the gripper motion domain_stop."""
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named()))
    done = rig.run_to_succeeded()
    rig.ok("dispatch", rig.dispatch_params(grip(0.0), motion_id="g-1", task_id="task-2"))
    before = len(stops(rig))
    ack = rig.ok("retire", rig.retire_req())
    assert len(stops(rig)) == before and rig.server.authority.fence(2).stop_id is None
    assert rig.lookup("g-1")["phase"] == "ACTIVE" and rig.lookup("m-1") == done
    rig.err("evidence", rig.evidence_params(ack["fence_seq"]), "BACKEND_UNCONFIRMED", "NO_FENCE_STOP")


def test_retire_replay_never_finalizes_a_later_sibling(rig):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named(), motion_id="m-1"))
    ack = rig.ok("retire", rig.retire_req())
    rig.ok("dispatch", rig.dispatch_params(grip(0.0), motion_id="g-1", task_id="task-2"))
    assert rig.ok("retire", rig.retire_req()) == ack
    assert rig.lookup("g-1")["phase"] == "ACTIVE"


def test_cancel_cancels_both_motions_user(rig):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named(), motion_id="m-1"))
    rig.ok("dispatch", rig.dispatch_params(grip(0.0), motion_id="g-1", task_id="task-2"))
    rec = rig.ok("cancel", rig.cancel_params("m-1"))
    assert (rec["motion_id"], rec["phase"], rec["reason"]) == ("m-1", "CANCELED", "user")
    assert (rig.lookup("g-1")["phase"], rig.lookup("g-1")["reason"]) == ("CANCELED", "user")
    assert stops(rig)[-1] == f"arm-exec:c1:{INST8}"
    rig.err("cancel", rig.cancel_params("m-1"), "NOT_ACTIVE")
    rig.err("cancel", rig.cancel_params("m-9"), "NOT_FOUND")
    rig.err("cancel", rig.cancel_params("m-1", task_id="task-9"), "NOT_FOUND")
    rig.driver.plan_answer = (True, [HOME, READY], "")
    rig.step(0.05)
    assert called(rig.driver, "execute") == []  # a late plan for a canceled motion never runs


def test_cancel_of_a_motion_waiting_for_its_arrival_proof_stops_and_cancels(rig):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named()))
    rig.driver.plan_answer = (True, [HOME, READY], "")
    rig.step(0.05)
    rig.driver.exec_answer = True
    rig.step(0.05)
    assert rig.lookup("m-1")["reason"] == "confirming"
    assert rig.ok("cancel", rig.cancel_params("m-1"))["phase"] == "CANCELED"
    rig.joints(READY)
    rig.step(0.01)
    assert rig.lookup("m-1")["phase"] == "CANCELED"


def test_lease_lapse_aborts_lease_expired_and_cancels_the_sibling(rig):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named(), motion_id="m-1", lease_ttl=200_000_000))
    rig.ok("dispatch", rig.dispatch_params(grip(0.0), motion_id="g-1", task_id="task-2"))
    rig.step(0.19)
    assert rig.lookup("m-1")["phase"] == "ACTIVE"
    rig.step(0.01)
    assert stops(rig)[-1] == f"arm-exec:l1:{INST8}"
    assert (rig.lookup("m-1")["phase"], rig.lookup("m-1")["reason"]) == ("ABORTED", "lease_expired")
    assert (rig.lookup("g-1")["phase"], rig.lookup("g-1")["reason"]) == ("CANCELED", "domain_stop")
    assert rig.ok("describe", {})["latched"] is False
    rig.step(0.1)
    assert len(stops(rig)) == 2  # the fence stop and one lease stop


def test_renew_extends_the_lease(rig):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named(), lease_ttl=200_000_000))
    rig.advance(0.15)
    renew = rig.renew_params("m-1", 2, ttl=200_000_000)
    assert rig.ok("renew", renew) == {}
    assert rig.ok("renew", renew) == {}  # the same renewal again
    rig.step(0.1)
    assert rig.lookup("m-1")["phase"] == "ACTIVE"
    rig.err("renew", rig.renew_params("m-1", 2, ttl=150_000_000), "REFUSED", "LEASE")  # equal, other content
    rig.err("renew", rig.renew_params("m-1", 4), "REFUSED", "LEASE")  # not last + 1
    rig.err("renew", rig.renew_params("m-1", 3, ttl=LEASE_MAX_TTL + 1), "REFUSED", "LEASE")
    rig.err("renew", rig.renew_params("m-1", 3, task_id="task-9"), "NOT_FOUND")
    rig.err("renew", rig.renew_params("m-9", 3), "NOT_FOUND")
    rig.step(0.11)
    assert rig.lookup("m-1")["reason"] == "lease_expired"
    rig.err("renew", rig.renew_params("m-1", 3), "NOT_ACTIVE")


def test_motion_past_its_budget_is_stopped_aborted_deadline_while_renew_keeps_the_lease(rig):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named(budget=300_000_000), motion_id="m-1", lease_ttl=150_000_000))
    rig.ok("dispatch", rig.dispatch_params(grip(0.0), motion_id="g-1", task_id="task-2"))
    rig.driver.plan_answer = (True, [HOME, MID, READY], "")
    for sequence in (2, 3):
        rig.step(0.1)
        assert rig.ok("renew", rig.renew_params("m-1", sequence, ttl=150_000_000)) == {}
    rig.step(0.09)  # 0.29 s
    assert rig.lookup("m-1")["phase"] == "ACTIVE"
    rig.step(0.01)  # 0.30 s: the budget is spent, the lease is still alive
    assert stops(rig)[-1] == f"arm-exec:d1:{INST8}"
    assert (rig.lookup("m-1")["phase"], rig.lookup("m-1")["reason"]) == ("ABORTED", "deadline")
    assert (rig.lookup("g-1")["phase"], rig.lookup("g-1")["reason"]) == ("CANCELED", "domain_stop")
    assert rig.ok("describe", {})["latched"] is False
    rig.err("renew", rig.renew_params("m-1", 4), "NOT_ACTIVE")


def test_valid_until_earlier_than_the_budget_is_the_hard_deadline(rig):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named(valid_until=until(rig.now_ns + 200_000_000))))
    rig.step(0.19)
    assert rig.lookup("m-1")["phase"] == "ACTIVE"
    rig.step(0.01)
    assert rig.lookup("m-1")["reason"] == "deadline" and stops(rig)[-1] == f"arm-exec:d1:{INST8}"


def test_dispatch_valid_until_in_the_past_is_refused_deadline(rig):
    rig.arm()
    rig.err("dispatch", rig.dispatch_params(named(valid_until=until(rig.now_ns))), "REFUSED", "DEADLINE")
    rig.err("dispatch", rig.dispatch_params(named(valid_until=until(rig.now_ns - 1))), "REFUSED", "DEADLINE")
    assert called(rig.driver, "begin_motion_async") == []


def test_dispatch_valid_until_of_a_foreign_clock_domain_is_bad_params(rig):
    rig.arm()
    future = until(rig.now_ns + 1_000_000_000, domain="another-boot")
    rig.err("dispatch", rig.dispatch_params(named(valid_until=future)), "REFUSED", "bad_params")
    assert called(rig.driver, "begin_motion_async") == []


def test_health_lapse_stops_cancels_health_expired_and_latches(rig):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named(), lease_ttl=LEASE_MAX_TTL))
    rig.t += 3.0
    rig.gate()
    rig.step()
    assert stops(rig)[-1] == f"arm-exec:h1:{INST8}"
    assert (rig.lookup("m-1")["phase"], rig.lookup("m-1")["reason"]) == ("CANCELED", "health_expired")
    assert rig.ok("describe", {})["latched"] is True


@pytest.mark.parametrize("kind", ["lease", "deadline"])
def test_lease_or_deadline_stop_that_raises_is_sent_again_on_the_next_tick(rig, kind):
    """The motions stay ACTIVE while the stop raises; the next tick sends a new stop and ends them as usual."""
    rig.arm()
    short = 200_000_000
    motion = named(budget=short) if kind == "deadline" else named()
    rig.ok("dispatch", rig.dispatch_params(motion, motion_id="m-1", lease_ttl=short if kind == "lease" else
                                           LEASE_MAX_TTL))
    rig.ok("dispatch", rig.dispatch_params(grip(0.0), motion_id="g-1", task_id="task-2"))
    rig.driver.raise_on.add("stop")
    rig.step(0.2)  # the lease or the deadline passed: its stop raises
    assert stops(rig) == [f"arm-exec:f1:{INST8}"]
    assert (rig.lookup("m-1")["phase"], rig.lookup("g-1")["phase"]) == ("ACTIVE", "ACTIVE")
    rig.step(0.01)  # raises again
    assert rig.lookup("m-1")["phase"] == "ACTIVE"
    rig.driver.raise_on.clear()
    rig.step(0.01)
    letter = "l" if kind == "lease" else "d"
    assert stops(rig) == [f"arm-exec:f1:{INST8}", f"arm-exec:{letter}3:{INST8}"]
    reason = "lease_expired" if kind == "lease" else "deadline"
    assert (rig.lookup("m-1")["phase"], rig.lookup("m-1")["reason"]) == ("ABORTED", reason)
    assert (rig.lookup("g-1")["phase"], rig.lookup("g-1")["reason"]) == ("CANCELED", "domain_stop")
    assert rig.ok("describe", {})["latched"] is False
    rig.step(0.1)
    assert len(stops(rig)) == 2


def test_health_stop_that_raises_is_sent_again_on_the_next_tick(rig):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named(), motion_id="m-1"))
    rig.driver.raise_on.add("stop")
    rig.t += 3.0
    rig.gate()
    rig.step()  # the health lapsed: latched at once, its stop raises
    assert rig.ok("describe", {})["latched"] is True
    assert stops(rig) == [f"arm-exec:f1:{INST8}"] and rig.lookup("m-1")["phase"] == "ACTIVE"
    rig.driver.raise_on.clear()
    rig.step(0.01)  # the same health stop again, before the lapsed lease's stop
    assert stops(rig) == [f"arm-exec:f1:{INST8}", f"arm-exec:h1:{INST8}"]
    assert (rig.lookup("m-1")["phase"], rig.lookup("m-1")["reason"]) == ("CANCELED", "health_expired")
    rig.step(0.1)
    assert len(stops(rig)) == 2


def test_gate_latch_cancels_estop_including_a_motion_waiting_for_its_proof(rig):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named()))
    rig.driver.plan_answer = (True, [HOME, READY], "")
    rig.step(0.05)
    rig.driver.exec_answer = True
    rig.step(0.05)
    rig.ok("dispatch", rig.dispatch_params(grip(0.0), motion_id="g-1", task_id="task-2"))
    rig.gate(latched=True)
    before = len(stops(rig))
    rig.step(0.01)
    assert (rig.lookup("m-1")["phase"], rig.lookup("m-1")["reason"]) == ("CANCELED", "estop")
    assert (rig.lookup("g-1")["phase"], rig.lookup("g-1")["reason"]) == ("CANCELED", "estop")
    assert len(stops(rig)) == before  # the estop stopped the arm; no stop of ours
    assert rig.ok("describe", {})["latched"] is True
    rig.err("dispatch", rig.dispatch_params(named(), motion_id="m-2"), "REFUSED", "LATCHED")


# =============================================================================
# dispatch replay (B16; Review Focus 1)
# =============================================================================


def test_dispatch_retry_after_end_returns_record(rig):
    rig.arm()
    params = rig.dispatch_params(named(valid_until=until(rig.now_ns + 1_000_000_000)), lease_ttl=1_000_000_000)
    first = rig.ok("dispatch", params)
    assert first["phase"] == "ACTIVE"
    assert rig.ok("dispatch", params) == first  # a lost reply: the retry is a lookup
    done = rig.run_to_succeeded()
    assert done["phase"] == "SUCCEEDED" and "measured" in done
    rig.t += 3.5  # the lease, valid_until and the health have all passed; the domain latches on the tick
    rig.gate()
    rig.step()
    assert rig.ok("describe", {})["latched"] is True
    assert rig.ok("dispatch", params) == done
    assert len(called(rig.driver, "begin_motion_async")) == 1 and len(called(rig.driver, "execute")) == 1
    other = dict(params, task_id="task-2")
    rig.err("dispatch", other, "REFUSED", "DUPLICATE_MOTION_ID")


# =============================================================================
# dispatch check order (Design 1-8 with B14-B16), one test per step
# =============================================================================

ORDER = (
    ("scope", "BACKEND_IDENTITY", "binding"),
    ("replay", "REFUSED", "DUPLICATE_MOTION_ID"),
    ("latched", "REFUSED", "LATCHED"),
    ("health", "REFUSED", "HEALTH"),
    ("lease", "REFUSED", "LEASE"),
    ("clock_domain", "REFUSED", "bad_params"),
    ("deadline", "REFUSED", "DEADLINE"),
    ("kind", "REFUSED", "bad_params"),
    ("motion_id", "REFUSED", "bad_params"),
    ("stamps", "BACKEND_UNCONFIRMED", "UNSTAMPED"),
    ("gate", "GATE_UNKNOWN", None),
)


@pytest.mark.parametrize("index", range(len(ORDER)), ids=[o[0] for o in ORDER])
def test_dispatch_check_order(rig, index):
    """The step fails together with every later step: its error answers, and nothing is started."""
    _, code, detail = ORDER[index]
    broken = {o[0] for o in ORDER[index:]}
    rig.arm()
    motion_id = "m-new"
    if "replay" in broken:
        rig.ok("dispatch", rig.dispatch_params(named("home", plan_only=True), motion_id="m-known"))
        motion_id = "m-known"  # a known id has the arm_api pattern: the motion_id break cannot apply too
    elif "motion_id" in broken:
        motion_id = "m.new"  # an id, but not arm_api's [A-Za-z0-9_-]{1,64}
    if "latched" in broken:
        rig.revoke("rv-2", epoch=rig.epoch)
    if "health" in broken:
        rig.advance(HEALTH_MAX_TTL / 1e9)  # past health_until, no tick in between
    motion = named("ready", budget=0 if "deadline" in broken else BUDGET,
                   valid_until=until(rig.now_ns + BUDGET, "another-boot") if "clock_domain" in broken else None)
    params = rig.dispatch_params(motion, motion_id=motion_id, resource="gripper" if "kind" in broken else "arm",
                                 lease_ttl=0 if "lease" in broken else LEASE_MAX_TTL,
                                 binding=dict(rig.binding, robot_id="robot-2") if "scope" in broken else None)
    if "stamps" in broken:
        rig.joints(stamped=False)
    if "gate" in broken:
        note_input(rig.state, "gate_status", rig.t - 3.0)
    started = len(called(rig.driver, "begin_motion_async"))
    rig.err("dispatch", params, code, detail)
    assert len(called(rig.driver, "begin_motion_async")) == started


def test_dispatch_with_every_check_passing_starts_the_motion(rig):
    rig.arm()
    rec = rig.ok("dispatch", rig.dispatch_params(named("ready")))
    assert rec["phase"] == "ACTIVE" and len(called(rig.driver, "begin_motion_async")) == 1


def test_dispatch_gripper_without_a_declared_gripper_is_no_end_effector(arm_only):
    arm_only.arm()
    arm_only.err("dispatch", arm_only.dispatch_params(grip(0.5)), "REFUSED", "no_end_effector")


@pytest.mark.parametrize("kind", ["arm_pose", "arm_relative"])
def test_dispatch_frame_other_than_base_is_bad_params(rig, kind):
    rig.arm()
    motion = {"kind": kind, "frame": "tool", "plan_only": False, "budget_ns": str(BUDGET)}
    motion.update({"position": [0.3, 0.0, 0.3]} if kind == "arm_pose" else {"dx": 0.0, "dy": 0.0, "dz": 0.01})
    rig.err("dispatch", rig.dispatch_params(motion), "REFUSED", "bad_params")


@pytest.mark.parametrize("detail,feed", [
    ("NEW_INSTANCE", lambda r: (r.joints(inst="adapter-2"), r.status(inst="adapter-2"))),
    ("BOOT_MISMATCH", lambda r: r.joints(boot="another-boot")),
])
def test_dispatch_stamp_step_details(rig, detail, feed):
    rig.arm()
    feed(rig)
    rig.err("dispatch", rig.dispatch_params(named()), "BACKEND_UNCONFIRMED", detail)


@pytest.mark.parametrize("silent", ["both", "arm_joint_state", "arm_status"])
def test_dispatch_after_a_silent_stream_is_unstamped_as_ready_is_false(rig, silent):
    """Ruling B23 (M1): step 7 also refuses ``UNSTAMPED`` when a required stream's newest message is older than the
    freshness bound ``describe.ready`` uses (2.0 s), so dispatch and ready agree; a plan-only motion skips it."""
    rig.arm()
    for _ in range(5):  # 2.5 s; the silent stream sends nothing
        rig.advance(0.5)
        if silent != "arm_joint_state" and silent != "both":
            rig.joints()
        if silent != "arm_status" and silent != "both":
            rig.status()
    rig.health()
    assert rig.ok("describe", {})["ready"] is False
    rig.err("dispatch", rig.dispatch_params(named()), "BACKEND_UNCONFIRMED", "UNSTAMPED")
    rig.err("dispatch", rig.dispatch_params(grip(0.0), motion_id="g-1"), "BACKEND_UNCONFIRMED", "UNSTAMPED")
    assert called(rig.driver, "begin_motion_async") == [] and called(rig.driver, "send_gripper") == []
    rig.ok("dispatch", rig.dispatch_params(named(plan_only=True), motion_id="m-plan"))
    rig.ok("cancel", rig.cancel_params("m-plan"))
    rig.streams()
    assert rig.ok("describe", {})["ready"] is True
    assert rig.ok("dispatch", rig.dispatch_params(named()))["phase"] == "ACTIVE"


def test_dispatch_gripper_needs_the_status_stream_stamped(rig):
    rig.arm()
    rig.status(stamped=False)
    rig.err("dispatch", rig.dispatch_params(grip(0.0)), "BACKEND_UNCONFIRMED", "UNSTAMPED")


# =============================================================================
# the motion kinds reach arm_api's path
# =============================================================================


def test_arm_joints_pose_and_relative_reach_the_driver(rig):
    rig.arm()
    joints = {"kind": "arm_joints", "positions": dict(zip(NAMES, READY)), "plan_only": True,
              "budget_ns": str(BUDGET)}
    rig.ok("dispatch", rig.dispatch_params(joints, motion_id="m-j"))
    assert called(rig.driver, "begin_motion_async")[-1][2] == {"joint_goal": READY, "execute": False}
    rig.ok("cancel", rig.cancel_params("m-j"))
    pose = {"kind": "arm_pose", "position": [0.3, 0.0, 0.3], "orientation": [0.0, 0.0, 0.70710678, 0.70710678],
            "frame": "base", "plan_only": True, "budget_ns": str(BUDGET)}
    rig.ok("dispatch", rig.dispatch_params(pose, motion_id="m-p"))
    assert called(rig.driver, "set_pose_target")[-1][1][0] == pytest.approx(
        [0.3, 0.0, 0.3, 0.70710678, 0.0, 0.0, 0.70710678])
    rig.ok("cancel", rig.cancel_params("m-p"))
    rig.driver.relative = CartesianPath([HOME, MID], 1.0, "", 0.0)
    relative = {"kind": "arm_relative", "dx": 0.0, "dy": 0.0, "dz": 0.01, "frame": "base", "plan_only": True,
                "budget_ns": str(BUDGET)}
    rec = rig.ok("dispatch", rig.dispatch_params(relative, motion_id="m-r"))
    assert called(rig.driver, "plan_relative_path")[-1][1] == (0.0, 0.0, 0.01)
    assert (rec["phase"], rec["executed"]) == ("SUCCEEDED", False) and "plan" in rec


@pytest.mark.parametrize("motion,detail", [
    ({"kind": "arm_named", "name": "nowhere"}, "unknown_name"),
    ({"kind": "arm_joints", "positions": dict(zip(NAMES, [9.0, 0.0, 0.0, 0.0]))}, "limits"),
    ({"kind": "arm_joints", "positions": dict(zip(NAMES[:3], [0.0, 0.0, 0.0]))}, "bad_params"),
    ({"kind": "arm_relative", "dx": 0.2, "dy": 0.0, "dz": 0.0, "frame": "base"}, "step_too_long"),
    ({"kind": "arm_pose", "position": [0.3, 0.0, 0.3], "orientation": [0.0, 0.0, 0.0, 0.0], "frame": "base"},
     "bad_params"),
])
def test_arm_api_refusals_are_mapped(rig, motion, detail):
    rig.arm()
    motion = dict(motion, plan_only=False, budget_ns=str(BUDGET))
    rig.err("dispatch", rig.dispatch_params(motion), "REFUSED", detail)
    rig.err("lookup", {"motion_id": "m-1"}, "NOT_FOUND")


def test_arm_api_gate_results_are_mapped(rig):
    rig.arm()
    rig.gate(latched=True)  # arm_api sees it before a tick latches the domain
    rig.err("dispatch", rig.dispatch_params(named()), "ESTOP_ACTIVE")
    rig.gate(latched=False)
    rig.ok("dispatch", rig.dispatch_params(named(), motion_id="m-1"))
    rig.err("dispatch", rig.dispatch_params(named(), motion_id="m-2"), "BUSY")


def test_busy_while_an_arm_record_waits_for_its_arrival_proof(rig):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named(), motion_id="m-1"))
    rig.driver.plan_answer = (True, [HOME, READY], "")
    rig.step(0.05)
    rig.driver.exec_answer = True
    rig.step(0.05)
    assert rig.lookup("m-1")["reason"] == "confirming"
    rig.err("dispatch", rig.dispatch_params(named("home"), motion_id="m-2"), "BUSY")
    rig.ok("dispatch", rig.dispatch_params(grip(0.0), motion_id="g-1"))  # the other resource is free


@pytest.mark.parametrize("last_error,code,detail", [
    ("end_effector_refused:out_of_range", "REFUSED", "bad_params"),
    ("no_end_effector", "REFUSED", "no_end_effector"),
    ("end_effector_dropped:estop_latched", "ESTOP_ACTIVE", None),
])
def test_driver_gripper_refusals_are_mapped(rig, last_error, code, detail):
    rig.arm()
    rig.driver.send_gripper_error = last_error
    rig.err("dispatch", rig.dispatch_params(grip(0.5)), code, detail)


@pytest.mark.parametrize("result,reason,expected", [
    ("gate_unknown", "no gate_status in the last 2.0 s", {"code": "GATE_UNKNOWN"}),
    ("estop_active", "estop", {"code": "ESTOP_ACTIVE"}),
    ("busy", "arm motion m-1 is active", {"code": "BUSY"}),
    ("refused", "unknown_name", {"code": "REFUSED", "detail": "unknown_name"}),
    ("refused", "limits", {"code": "REFUSED", "detail": "limits"}),
    ("refused", "step_too_long", {"code": "REFUSED", "detail": "step_too_long"}),
    ("refused", "bad_params", {"code": "REFUSED", "detail": "bad_params"}),
    ("refused", "no_end_effector", {"code": "REFUSED", "detail": "no_end_effector"}),
    ("refused", "multi_chain", {"code": "REFUSED", "detail": "multi_chain"}),
    ("refused", "duplicate_motion_id", {"code": "REFUSED", "detail": "DUPLICATE_MOTION_ID"}),
    ("refused", "end_effector_refused:not_finite", {"code": "REFUSED", "detail": "bad_params"}),
    ("refused", "end_effector_dropped:estop_latched", {"code": "ESTOP_ACTIVE"}),
    ("refused", "something_new", {"code": "REFUSED", "detail": "bad_params"}),
    ("not_allowed", "managed by arm-exec/2", {"code": "REFUSED", "detail": "bad_params"}),
])
def test_arm_api_result_mapping(result, reason, expected):
    error = api_error({"result": result, "reason": reason})
    SCHEMA.validate("ArmError", error)
    assert {k: error[k] for k in expected} == expected


# =============================================================================
# lookup, state, retention
# =============================================================================


def test_lookup_unknown_is_not_found(rig):
    rig.err("lookup", {"motion_id": "m-1"}, "NOT_FOUND")


def test_state_value(rig):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named()))
    rig.status(ee=EndEffectorState("gripper", 1.0, None, None, "idle", None))
    value = rig.ok("state", {})
    assert value["binding"] == rig.binding and (value["control_epoch"], value["latched"]) == ("2", False)
    assert value["joints"]["names"] == list(NAMES) and value["joints"]["positions"] == HOME
    assert value["joints"]["sample"]["source_instance"] == ADAPTER
    assert value["tool_pose"]["sample"] == value["joints"]["sample"]
    assert value["gripper"]["sample"]["source_id"] == "arm_status"
    assert [m["motion_id"] for m in value["motions"]] == ["m-1"]
    rig.joints(stamped=False)
    assert rig.ok("state", {})["joints"]["sample"] is None


def test_state_before_any_joint_state(arm_only):
    value = arm_only.ok("state", {})
    assert value["joints"]["positions"] == [] and value["joints"]["sample"] is None and value["gripper"] is None


def test_at_least_max_motions_records_are_kept(ref_arm_description_env):
    rig = Rig(max_motions=40)
    rig.arm()
    for n in range(41):
        rig.ok("dispatch", rig.dispatch_params(grip(0.5, plan_only=True), motion_id=f"g-{n}"))
    for n in range(1, 41):
        assert rig.lookup(f"g-{n}")["phase"] == "SUCCEEDED"
    assert rig.state.book.get("g-1") is not None  # arm_api's book keeps max_motions too


# =============================================================================
# envelope: the generic reply, the token, the size limit, no reply on a driver error
# =============================================================================


def test_generic_reply_is_the_vector():
    vectors = {v["name"]: v for v in json.loads(VECTORS_PATH.read_text(encoding="utf-8"))}
    assert GENERIC_REPLY == vectors["reply-generic-error"]["canonical"].encode("utf-8")


def test_bad_token_reply_is_the_generic_one(rig, capsys, caplog):
    """Review Focus 5: a wrong token gets the bytes of a malformed request, and the token is never logged."""
    caplog.set_level(logging.DEBUG)
    malformed = rig.server.handle(b"{not json", rig.t, rig.now_ns)
    assert malformed == GENERIC_REPLY
    for token in ("wrong-token", TOKEN[:-1] + "X", TOKEN + "0", "x" * 8192):
        assert rig.send("describe", {}, token=token) == malformed
    good = parse_strict(rig.send("describe", {}))
    assert good["ok"] is True and TOKEN not in json.dumps(good)
    rig.driver.raise_on.add("stop")
    assert rig.send("revoke", rig.revoke_req()) is None  # the driver raised: no reply, a log line
    captured = capsys.readouterr()
    assert "revoke" in captured.out
    assert TOKEN not in captured.out + captured.err + caplog.text


@pytest.mark.parametrize("raw", [
    b"", b"[]", b'"x"', b"\xff", b'{"v":"arm-exec/2","id":"r","op":"describe","params":{}}',
    b'{"v":"arm-exec/2","id":"r","token":5,"op":"describe","params":{}}',
])
def test_malformed_requests_get_the_generic_reply(rig, raw):
    assert rig.server.handle(raw, rig.t, rig.now_ns) == GENERIC_REPLY


@pytest.mark.parametrize("req", [
    {"v": "arm-exec/1", "id": "r", "token": TOKEN, "op": "describe", "params": {}},
    {"v": "arm-exec/2", "id": "r", "token": TOKEN, "op": "estop", "params": {}},
    {"v": "arm-exec/2", "id": "r", "token": TOKEN, "op": "describe", "params": {"x": 1}},
    {"v": "arm-exec/2", "id": "r", "token": TOKEN, "op": "lookup", "params": {"motion_id": "a b"}},
    {"v": "arm-exec/2", "id": "r", "token": TOKEN, "op": "describe", "params": {}, "extra": 1},
    {"v": "arm-exec/2", "id": "r r", "token": TOKEN, "op": "describe", "params": {}},
])
def test_requests_the_decoder_rejects_get_the_generic_reply(rig, req):
    assert rig.server.handle(json.dumps(req).encode("utf-8"), rig.t, rig.now_ns) == GENERIC_REPLY


def test_datagram_over_65507_bytes_gets_the_generic_reply(rig):
    req = json.dumps({"v": "arm-exec/2", "id": "r", "token": TOKEN, "op": "describe", "params": {}})
    exact = req[:-1] + " " * (65507 - len(req)) + "}"
    assert len(exact) == 65507 and parse_strict(rig.server.handle(exact.encode(), rig.t, rig.now_ns))["ok"]
    over = req[:-1] + " " * (65508 - len(req)) + "}"
    assert len(over) == 65508
    assert rig.server.handle(over.encode(), rig.t, rig.now_ns) == GENERIC_REPLY


def test_dispatch_whose_driver_call_raises_gets_no_reply_a_stop_and_an_aborted_failed_record(rig, capsys):
    """Ruling B24: the dispatch gets no reply (unknown outcome), the domain is stopped, and the motion is recorded
    ``ABORTED`` ``failed`` with its params digest: lookup and the replay answer it, nothing is applied again."""
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(grip(0.0), motion_id="g-1", task_id="task-2"))
    rig.driver.raise_on.add("begin_motion_async")
    params = rig.dispatch_params(named())
    assert rig.send("dispatch", params) is None
    rec = rig.lookup("m-1")
    assert (rec["phase"], rec["reason"], rec["plan_only"], rec["executed"]) == ("ABORTED", "failed", False, True)
    assert stops(rig)[-1] == f"arm-exec:c1:{INST8}"  # best effort: whatever was sent is stopped
    assert (rig.lookup("g-1")["phase"], rig.lookup("g-1")["reason"]) == ("CANCELED", "domain_stop")
    assert not rig.server.authority.latched  # the stop was sent: nothing runs without a record
    rig.driver.raise_on.clear()
    assert rig.ok("dispatch", params) == rec  # the retry is a lookup (B16)
    rig.err("dispatch", dict(params, task_id="task-9"), "REFUSED", "DUPLICATE_MOTION_ID")
    assert len(called(rig.driver, "begin_motion_async")) == 1
    assert rig.state.book.get("m-1").state == "ABORTED"  # arm_api's history has it too
    assert TOKEN not in capsys.readouterr().out


RELATIVE = {"kind": "arm_relative", "dx": 0.0, "dy": 0.0, "dz": 0.01, "frame": "base", "plan_only": False,
            "budget_ns": str(BUDGET)}


@pytest.mark.parametrize("failing", ["send_gripper", "execute"])
def test_dispatch_whose_driver_call_and_stop_both_raise_latches_the_domain(rig, failing):
    """``send_gripper`` and an arm_relative's ``execute`` may reach the adapter before they raise; when the stop after
    them raises too, a motion may still run although its record is ``ABORTED`` ``failed`` (Ruling B24), with no lease
    or deadline left to stop it. The domain latches and needs a revoke: a retry of the same dispatch returns that
    record and a new motion is ``LATCHED`` (never a second motion) until revoke, evidence and rearm prove the domain
    stopped."""
    rig.arm()
    rig.driver.relative = CartesianPath([HOME, MID], 1.0, "", 0.0)
    params = rig.dispatch_params(grip(0.0) if failing == "send_gripper" else dict(RELATIVE), motion_id="x-1")
    rig.driver.raise_on.update({failing, "stop"})
    assert rig.send("dispatch", params) is None  # unknown outcome: no reply (Design, "Unknown outcome")
    assert rig.server.authority.latched and rig.server.authority.needs_revoke
    rig.driver.raise_on.clear()
    assert rig.ok("describe", {})["latched"] is True
    rec = rig.lookup("x-1")
    assert (rec["phase"], rec["reason"], rec["executed"]) == ("ABORTED", "failed", True)  # B24
    assert rig.ok("dispatch", params) == rec  # the retry is a lookup: never a second motion
    other = dict(params, motion_id="x-2")
    rig.err("dispatch", other, "REFUSED", "LATCHED")
    assert len(called(rig.driver, failing)) == 1


def test_arm_relative_whose_execute_raises_is_never_applied_again(rig):
    """Ruling B24: an ``arm_relative`` step may have reached the adapter before ``execute`` raised; a retry of the
    same dispatch returns the ``ABORTED`` ``failed`` record and never moves the arm a second step."""
    rig.arm()
    rig.driver.relative = CartesianPath([HOME, MID], 1.0, "", 0.0)
    params = rig.dispatch_params(dict(RELATIVE), motion_id="r-1")
    rig.driver.raise_on.add("execute")
    assert rig.send("dispatch", params) is None
    rig.driver.raise_on.clear()
    rec = rig.lookup("r-1")
    assert (rec["phase"], rec["reason"], rec["plan_only"], rec["executed"]) == ("ABORTED", "failed", False, True)
    assert stops(rig)[-1] == f"arm-exec:c1:{INST8}" and not rig.server.authority.latched
    for _ in range(2):
        assert rig.ok("dispatch", params) == rec
    rig.step(0.05)
    assert rig.lookup("r-1") == rec  # final
    assert len(called(rig.driver, "execute")) == 1 and len(called(rig.driver, "plan_relative_path")) == 1


def test_plan_only_dispatch_whose_driver_call_raises_is_recorded_not_executed(rig):
    rig.arm()
    rig.driver.raise_on.add("begin_motion_async")
    assert rig.send("dispatch", rig.dispatch_params(named(plan_only=True))) is None
    rec = rig.lookup("m-1")
    assert (rec["phase"], rec["reason"], rec["plan_only"], rec["executed"]) == ("ABORTED", "failed", True, False)


def test_cancel_whose_stop_raises_gets_no_reply_latches_and_keeps_the_motions_active(rig):
    """The cancel stop may not have reached the arm: nothing is reported ``CANCELED``, and the domain latches and needs
    a revoke (as a retire whose stop raises); the revoke's fence stop then ends the motions."""
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named(), motion_id="m-1"))
    rig.ok("dispatch", rig.dispatch_params(grip(0.0), motion_id="g-1", task_id="task-2"))
    rig.driver.raise_on.add("stop")
    assert rig.send("cancel", rig.cancel_params("m-1")) is None  # unknown outcome: no reply
    assert rig.server.authority.latched and rig.server.authority.needs_revoke
    rig.driver.raise_on.clear()
    assert (rig.lookup("m-1")["phase"], rig.lookup("g-1")["phase"]) == ("ACTIVE", "ACTIVE")
    rig.err("dispatch", rig.dispatch_params(named("home"), motion_id="m-2"), "REFUSED", "LATCHED")
    rig.revoke("rv-2", epoch=rig.epoch)
    assert (rig.lookup("m-1")["phase"], rig.lookup("m-1")["reason"]) == ("CANCELED", "revoked")
    assert (rig.lookup("g-1")["phase"], rig.lookup("g-1")["reason"]) == ("CANCELED", "revoked")
    assert not rig.server.authority.needs_revoke  # this revoke is the fresh fence a rearm needs


# =============================================================================
# guarantees carried from the Task 4 and Task 5 reviews
# =============================================================================


def test_evidence_joint_window_starts_at_the_confirmation_and_the_ack_with_the_system_instance(rig, monkeypatch):
    calls = []
    real = rig.server.samples.joint_role

    def spy(after_ns, source_instance, window_ns):
        calls.append((after_ns, source_instance, window_ns))
        return real(after_ns=after_ns, source_instance=source_instance, window_ns=window_ns)

    monkeypatch.setattr(rig.server.samples, "joint_role", spy)
    rig.streams()
    fence = rig.revoke()
    rig.advance(0.005)
    rig.joints()  # after the ack, before the confirmation: outside the window
    rig.confirm(fence)
    envelope = rig.ok("evidence", rig.evidence_params(1))
    changed = int(envelope["roles"]["system"]["stop_changed_at"]["value_ns"])
    assert changed > int(fence["ack_at_ns"])
    assert calls == [(max(changed, int(fence["ack_at_ns"])), ADAPTER, WINDOW)]
    assert int(envelope["roles"]["joint_motion"]["window_start"]["value_ns"]) >= changed
    assert envelope["roles"]["joint_motion"]["samples"] == "3"


def test_rearm_system_role_is_the_latest_revokes_stop(rig, monkeypatch):
    calls = []
    real = rig.server.samples.system_role

    def spy(stop_id, ack_ns, active):
        calls.append((stop_id, ack_ns, active))
        return real(stop_id, ack_ns, active)

    monkeypatch.setattr(rig.server.samples, "system_role", spy)
    rig.streams()
    rig.health()
    rig.revoke("rv-1")
    fence = rig.revoke("rv-2")
    rig.confirm(fence)
    calls.clear()
    rig.ok("rearm", rig.rearm_params(fence))
    assert calls == [(f"arm-exec:f2:{INST8}", int(fence["ack_at_ns"]), False)]


def test_rearm_with_a_stale_gate_is_gate_unknown(rig, monkeypatch):
    seen = []
    real = rig.server.authority.rearm
    monkeypatch.setattr(rig.server.authority, "rearm",
                        lambda params, now_ns, gate, system: seen.append(gate) or real(params, now_ns, gate, system))
    rig.streams()
    rig.health()
    fence = rig.revoke()
    rig.confirm(fence)
    note_input(rig.state, "gate_status", rig.t - 3.0)
    rig.err("rearm", rig.rearm_params(fence), "GATE_UNKNOWN")
    assert seen == [None]


def test_leases_and_deadlines_hold_active_motions_only(rig, monkeypatch):
    seen = []
    real = rig.server.authority.on_tick

    def spy(now_ns, gate_latched, leases, deadlines=None):
        seen.append((dict(leases), dict(deadlines or {})))
        return real(now_ns, gate_latched, leases, deadlines)

    monkeypatch.setattr(rig.server.authority, "on_tick", spy)
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named(), motion_id="m-1"))
    rig.ok("dispatch", rig.dispatch_params(grip(0.5, plan_only=True), motion_id="g-1"))
    rig.step(0.01)
    leases, deadlines = seen[-1]
    assert set(leases) == set(deadlines) == {"m-1"}
    rig.ok("cancel", rig.cancel_params("m-1"))
    rig.step(0.01)
    assert seen[-1] == ({}, {})


def test_revoke_sets_revoked_by_on_every_record_it_finalizes(rig):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named(), motion_id="m-1"))
    rig.ok("dispatch", rig.dispatch_params(grip(0.0), motion_id="g-1", task_id="task-2"))
    fence = rig.revoke("rv-2", epoch=rig.epoch)
    for motion_id in ("m-1", "g-1"):
        rec = rig.lookup(motion_id)
        assert (rec["phase"], rec["reason"]) == ("CANCELED", "revoked")
        assert rig.server.records[motion_id].revoked_by == int(fence["fence_seq"])
    err = rig.err("retire", rig.retire_req("rt-1", "task-2", "g-1"), "FENCE_SUPERSEDED")
    assert err["superseded"]["current_operation_id"] == "rv-2"


@pytest.mark.parametrize("op", ["revoke", "retire"])
def test_ack_time_is_read_just_before_the_fence_and_its_stop(rig, op):
    rig.arm()
    rig.ok("dispatch", rig.dispatch_params(named()))
    rig.clock_offset_ns = 7  # the clock moved on since the tick's now_ns
    del rig.driver.calls[:]
    ack = rig.ok(op, rig.revoke_req("rv-2", epoch=rig.epoch) if op == "revoke" else rig.retire_req())
    assert ack["ack_at_ns"] == str(rig.now_ns + 7)
    names = [c[0] for c in rig.driver.calls]
    assert names.index("clock_ns") < names.index("stop") and names.count("clock_ns") == 1


@pytest.mark.parametrize("revoke_first", [False, True], ids=["tick-then-revoke", "revoke-then-tick"])
def test_revoke_while_the_gate_is_latched_stays_voided_in_either_tick_order(rig, revoke_first):
    rig.arm()
    rig.gate(latched=True)  # operator estop held
    if revoke_first:
        fence = rig.revoke("rv-2", epoch=rig.epoch)
        rig.step(0.01)
    else:
        rig.step(0.01)
        fence = rig.revoke("rv-2", epoch=rig.epoch)
    rig.confirm(fence)
    rig.gate(latched=False)  # operator release
    rig.step(0.01)
    rig.health()
    rig.err("rearm", rig.rearm_params(fence, attempt_id="a-9"), "REFUSED", "REVOKE_REQUIRED")
    fence = rig.revoke("rv-3", epoch=rig.epoch)  # after the release: the fresh fence
    rig.confirm(fence)
    assert rig.ok("rearm", rig.rearm_params(fence, attempt_id="a-10"))["control_epoch"] == str(rig.epoch + 1)


def test_records_is_a_pure_layer():
    tree = ast.parse(open(records_module.__file__, encoding="utf-8").read())
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module or "")
    assert not {m for m in modules if m.split(".")[0] in ("dora", "socket", "time", "os")}, modules
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not names & {"open", "print", "input", "time", "socket"}
