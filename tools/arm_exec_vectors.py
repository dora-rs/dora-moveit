#!/usr/bin/env python3
"""Build the arm-exec/2 test vectors and the SHA-256 files of the published schema and vectors.

Vectors are written from Python values below (synthetic numbers only: stamps 100, 110, 120...). Each entry is
``{name, kind, raw, valid, canonical?}`` like the nav-exec/2 vector file; ``canonical`` is on the valid entries.

    python tools/arm_exec_vectors.py           write the vectors file and both .sha256 files
    python tools/arm_exec_vectors.py --check   exit 1 when a file is out of date (writes nothing)
"""

import copy
import hashlib
import json
import sys

from dora_moveit.arm_exec import SCHEMA_PATH, VECTORS_PATH
from dora_moveit.arm_exec.codec import WireError, canonical, load_schema, parse_strict


def binding(resources=("arm",)):
    return {"robot_id": "robot", "boot_id": "boot", "backend_instance": "backend", "resources": list(resources)}


def st(ns, unc="1"):
    return {"value_ns": str(ns), "clock_domain": "boot", "uncertainty_ns": unc}


def req(op, params, **over):
    return {"v": "arm-exec/2", "id": f"req-{op}", "token": "secret", "op": op, "params": params, **over}


def reply_ok(value=None, rid="req-1"):
    return {"v": "arm-exec/2", "id": rid, "ok": True, "value": {} if value is None else value}


def reply_err(error, rid="req-1"):
    return {"v": "arm-exec/2", "id": rid, "ok": False, "value": None, "error": error}


PLAN = {"duration_s": 1.5, "points": 10, "max_joint_change_rad": 0.5, "final_joints": {"j1": 0.5, "j2": -0.25}}
MEASURED = {"source_id": "arm_joint_state", "seq": "7", "sampled_at": st(150),
            "positions": {"j1": 0.505, "j2": -0.25}, "tolerance_rad": 0.01}
GRIPPER_MEASURED = {"outcome": "reached", "position": 0.5, "source_id": "arm_status", "seq": "8",
                    "sampled_at": st(150)}


def record(resource="arm", phase="SUCCEEDED", executed=True, plan_only=False, **extra):
    r = {"motion_id": "m1", "task_id": "task-1", "resource": resource, "control_epoch": "1",
         "backend_instance": "backend", "phase": phase, "reason": "done", "plan_only": plan_only,
         "executed": executed}
    r.update(extra)
    return r


def revoke_request(binding_=None):
    return {"binding": binding_ or binding(), "simulated": True, "operation_id": "revoke-1", "control_epoch": "1",
            "kind": "revoke", "stop_revision": "1"}


def retire_request():
    return {"binding": binding(), "simulated": True, "operation_id": "retire-1", "control_epoch": "1",
            "kind": "retire", "task_id": "task-1", "motion_id": "m1"}


REVOKE_RECEIPT = {"robot_id": "robot", "backend_instance": "backend", "control_epoch": "1",
                  "resources": ["arm"], "revoked": True}
RETIRE_RECEIPT = {"robot_id": "robot", "backend_instance": "backend", "control_epoch": "1", "resource": "arm",
                  "task_id": "task-1", "motion_id": "m1", "retired": True}


def fence_ack(request, receipt, seq="1"):
    return {"request": request, "receipt": receipt, "fence_seq": seq, "applied_fence_seq": seq,
            "ack_at_ns": "110"}


SYSTEM = {"source_id": "arm_status", "source_instance": "adapter", "seq": "3", "sampled_at": st(125),
          "stop_id": "arm-exec:f1:backend", "stop_state": "confirmed", "stop_changed_at": st(120)}
JOINT = {"source_id": "arm_joint_state", "source_instance": "adapter", "first_seq": "10", "last_seq": "20",
         "samples": "11", "window_start": st(130), "window_end": st(340), "max_gap_ns": "20",
         "joint_position_range_rad": {"j1": 0.0005, "j2": 0.0}}
GRIPPER_ROLE = {"source_id": "arm_status", "source_instance": "adapter", "seq": "4", "sampled_at": st(126),
                "state": "idle", "fault": None}


def envelope(gripper=False):
    b = binding(("arm", "gripper") if gripper else ("arm",))
    request = revoke_request(b)
    receipt = dict(REVOKE_RECEIPT, resources=b["resources"])
    roles = {"system": SYSTEM, "joint_motion": JOINT}
    if gripper:
        roles["gripper"] = GRIPPER_ROLE
    return {"binding": b, "simulated": True, "control_epoch": "1", "fence": fence_ack(request, receipt),
            "roles": roles}


CAPS = ["arm.motion/2", "arm.lease/2", "arm.fence/2", "arm.stop_evidence/2"]


def describe_value(gripper=False):
    return {"protocol": "arm-exec/2", "binding": binding(("arm", "gripper") if gripper else ("arm",)),
            "simulated": True, "ready": True, "restart_required": False, "control_epoch": "1", "latched": True,
            "capabilities": CAPS + (["gripper.motion/2"] if gripper else []),
            "api_capabilities": {"v": "1.0"}, "max_motions": 32}


ATTEMPT = {"binding": binding(), "simulated": True, "attempt_id": "attempt-1", "expected_epoch": "1",
           "new_epoch": "2", "stop_revision": "1", "reason": "operator", "D_adapter": "200", "D_relay": "210",
           "D_provider": "220"}
HEALTH = {"binding": binding(), "simulated": True, "sequence": "1", "issued_at_ns": "100",
          "valid_until_ns": "150"}


def mutated(value, path, new):
    """A deep copy of value with the dotted path replaced (``None`` new value deletes the key)."""
    out = copy.deepcopy(value)
    node = out
    *head, last = path.split(".")
    for part in head:
        node = node[part]
    if new is DELETE:
        del node[last]
    else:
        node[last] = new
    return out


DELETE = object()


def lease(valid_until="150"):
    return {"sequence": "1", "valid_until_ns": valid_until}


def dispatch(motion, resource="arm"):
    return {"binding": binding(("arm", "gripper") if resource == "gripper" else ("arm",)), "control_epoch": "1",
            "task_id": "task-1", "motion_id": "m1", "resource": resource, "motion": motion, "lease": lease()}


def motion(kind, **fields):
    return {"kind": kind, "plan_only": False, "budget_ns": "200", **fields}



def build():
    """Return the vector list as (name, kind, value-or-raw-text, valid) tuples."""
    v = []

    def add(name, kind, value, valid=True):
        v.append((name, kind, value, valid))

    add("binding-arm", "Binding", binding())
    add("binding-arm-gripper", "Binding", binding(("arm", "gripper")))
    add("binding-gripper-only", "Binding", binding(("gripper",)), False)
    add("binding-gripper-before-arm", "Binding", binding(("gripper", "arm")), False)
    add("binding-no-resources", "Binding", binding(()), False)
    add("source-time", "SourceTime", st(100))
    add("source-time-uncertainty-above-value", "SourceTime", st(100, "101"), False)
    add("empty-params", "EmptyParams", {})
    add("empty-params-extra-key", "EmptyParams", {"x": 1}, False)

    add("health-pulse", "HealthPulse", HEALTH)
    for bad in ("0", "00", "01", "-1", "1.0", "1 ", "+1", "18446744073709551616", "1e2", ""):
        add(f"health-pulse-bad-seq-{bad!r}", "HealthPulse", mutated(HEALTH, "sequence", bad), False)
    for bad in (1, 1.0, True, None):
        add(f"health-pulse-bad-seq-{bad!r}", "HealthPulse", mutated(HEALTH, "sequence", bad), False)
    add("health-pulse-u64-max", "HealthPulse", mutated(HEALTH, "sequence", "18446744073709551615"))
    add("health-pulse-deadline-ended", "HealthPulse", mutated(HEALTH, "valid_until_ns", "100"), False)

    m_named = motion("arm_named", name="home")
    m_pose = motion("arm_pose", position=[0.1, 0.0, 0.5], orientation=[0.0, 0.0, 0.0, 1.0], frame="base")
    add("dispatch-arm-named", "DispatchParams", dispatch(m_named))
    add("dispatch-arm-joints", "DispatchParams",
        dispatch(motion("arm_joints", positions={"j1": 0.5, "j2": -0.25}, valid_until=st(150, "0"))))
    add("dispatch-arm-pose", "DispatchParams", dispatch(m_pose))
    add("dispatch-arm-pose-orientation-null", "DispatchParams",
        dispatch(dict(m_pose, orientation=None, plan_only=True)))
    add("dispatch-arm-pose-without-orientation", "DispatchParams",
        dispatch(mutated(m_pose, "orientation", DELETE)))
    add("dispatch-arm-relative", "DispatchParams",
        dispatch(motion("arm_relative", dx=0.01, dy=0.0, dz=-0.01, frame="base")))
    add("dispatch-gripper", "DispatchParams", dispatch(motion("gripper", position=0.5, effort=0.25), "gripper"))
    add("dispatch-gripper-effort-null", "DispatchParams",
        dispatch(motion("gripper", position=0.5, effort=None, plan_only=True), "gripper"))
    add("dispatch-gripper-without-effort", "DispatchParams", dispatch(motion("gripper", position=0.5), "gripper"))
    add("dispatch-valid-until-null", "DispatchParams", dispatch(dict(m_named, valid_until=None)))
    add("dispatch-valid-until", "DispatchParams", dispatch(dict(m_named, valid_until=st(150, "0"))))
    vu = {"value_ns": "150", "uncertainty_ns": "0", "clock_domain": "boot"}
    add("valid-until", "ValidUntil", vu)
    add("dispatch-valid-until-foreign-domain", "DispatchParams",
        dispatch(dict(m_named, valid_until=dict(vu, clock_domain="host clock"))))
    add("dispatch-valid-until-uncertainty-above-value", "DispatchParams",
        dispatch(dict(m_named, valid_until=dict(vu, uncertainty_ns="151"))))
    add("dispatch-valid-until-missing-clock-domain", "DispatchParams",
        dispatch(dict(m_named, valid_until=mutated(vu, "clock_domain", DELETE))), False)
    add("dispatch-valid-until-value-not-canonical", "DispatchParams",
        dispatch(dict(m_named, valid_until=dict(vu, value_ns="01"))), False)
    add("dispatch-valid-until-extra-key", "DispatchParams",
        dispatch(dict(m_named, valid_until=dict(vu, extra=1))), False)
    add("dispatch-arm-joints-65-joints", "DispatchParams",
        dispatch(motion("arm_joints", positions={f"j{i}": 0.0 for i in range(65)})))
    add("dispatch-budget-as-number", "DispatchParams", dispatch(dict(m_named, budget_ns=200)), False)
    add("dispatch-plan-only-top-level", "DispatchParams", dict(dispatch(m_named), plan_only=False), False)
    add("dispatch-missing-budget", "DispatchParams", dispatch(mutated(m_named, "budget_ns", DELETE)), False)
    add("dispatch-missing-plan-only", "DispatchParams", dispatch(mutated(m_named, "plan_only", DELETE)), False)
    add("dispatch-move-to", "DispatchParams",
        dispatch({"kind": "move_to", "frame": "map", "x": 1.0, "y": 0.0, "mode": "static_target",
                  "limits": {"linear_speed_m_s": 0.2, "angular_speed_rad_s": 0.5}, "budget_ns": "200"}),
        False)
    add("dispatch-arm-pose-orientation-3", "DispatchParams",
        dispatch(dict(m_pose, orientation=[0.0, 0.0, 1.0])), False)
    add("dispatch-extra-motion-key", "DispatchParams", dispatch(dict(m_named, extra=1)), False)
    add("dispatch-lease-sequence-2", "DispatchParams", mutated(dispatch(m_named), "lease.sequence", "2"), False)
    add("dispatch-lease-valid-until-zero", "DispatchParams",
        mutated(dispatch(m_named), "lease.valid_until_ns", "0"), False)
    add("dispatch-lease-valid-until-one", "DispatchParams", mutated(dispatch(m_named), "lease.valid_until_ns", "1"))
    add("dispatch-arm-joints-name-with-slash", "DispatchParams",
        dispatch(motion("arm_joints", positions={"arm/j1": 0.5, "arm/j2": -0.25})))
    add("dispatch-resource-unknown", "DispatchParams", mutated(dispatch(m_named), "resource", "base"), False)
    add("motion-arm-named", "Motion", m_named)
    add("request-dispatch", "ArmRequest", req("dispatch", dispatch(m_named)))
    add("request-dispatch-without-lease", "ArmRequest",
        req("dispatch", mutated(dispatch(m_named), "lease", DELETE)), False)

    add("lookup-params", "LookupParams", {"motion_id": "m1"})
    add("renew-params", "RenewParams", {"binding": binding(), "control_epoch": "1", "task_id": "task-1",
                                        "motion_id": "m1", "sequence": "2", "valid_until_ns": "150"})
    add("renew-params-sequence-zero", "RenewParams",
        {"binding": binding(), "control_epoch": "1", "task_id": "task-1", "motion_id": "m1", "sequence": "0",
         "valid_until_ns": "150"}, False)
    add("cancel-params", "CancelParams", {"binding": binding(), "control_epoch": "1", "task_id": "task-1",
                                          "motion_id": "m1"})
    add("evidence-params", "EvidenceParams", {"binding": binding(), "control_epoch": "1", "after_fence_seq": "1",
                                              "window_ns": "200"})
    add("evidence-params-window-zero", "EvidenceParams",
        {"binding": binding(), "control_epoch": "1", "after_fence_seq": "1", "window_ns": "0"}, False)

    add("plan", "Plan", PLAN)
    add("plan-points-as-string", "Plan", mutated(PLAN, "points", "10"), False)
    add("plan-negative-duration", "Plan", mutated(PLAN, "duration_s", -1.0), False)
    add("measured", "Measured", MEASURED)
    add("gripper-measured", "GripperMeasured", GRIPPER_MEASURED)
    # B21: a measured opening is reported as measured, never bounded (the SDK's MeasuredGripper.position is not)
    add("gripper-measured-position-above-one", "GripperMeasured", mutated(GRIPPER_MEASURED, "position", 1.0000001))
    add("gripper-measured-position-below-zero", "GripperMeasured", mutated(GRIPPER_MEASURED, "position", -0.001))
    add("gripper-measured-outcome-failed", "GripperMeasured", mutated(GRIPPER_MEASURED, "outcome", "failed"), False)

    add("lookup-arm-executed-measured", "MotionRecord", record(plan=PLAN, measured=MEASURED))
    add("lookup-arm-plan-only", "MotionRecord", record(executed=False, plan_only=True, plan=PLAN))
    add("lookup-arm-already-there", "MotionRecord", record(executed=False, plan=PLAN))
    add("lookup-arm-plan-only-with-measured", "MotionRecord",
        record(executed=False, plan_only=True, plan=PLAN, measured=MEASURED), False)
    add("lookup-arm-active", "MotionRecord", record(phase="ACTIVE", executed=True, reason="executing"))
    add("lookup-arm-aborted-with-plan", "MotionRecord",
        record(phase="ABORTED", executed=True, reason="execution_failed", plan=PLAN))
    add("lookup-gripper-reached", "MotionRecord",
        record("gripper", measured=GRIPPER_MEASURED))
    add("lookup-gripper-blocked", "MotionRecord",
        record("gripper", measured=dict(GRIPPER_MEASURED, outcome="blocked", position=0.25)))
    add("lookup-gripper-reached-position-above-one", "MotionRecord",
        record("gripper", measured=dict(GRIPPER_MEASURED, position=1.0000001)))
    add("lookup-gripper-plan-only", "MotionRecord", record("gripper", executed=False, plan_only=True))
    add("lookup-gripper-plan-only-with-measured", "MotionRecord",
        record("gripper", executed=False, plan_only=True, measured=GRIPPER_MEASURED), False)
    add("lookup-gripper-executed-without-measured", "MotionRecord", record("gripper"), False)
    add("lookup-gripper-active", "MotionRecord", record("gripper", phase="ACTIVE", reason="executing"))
    add("lookup-aborted-lease-expired", "MotionRecord",
        record(phase="ABORTED", reason="lease_expired", plan=PLAN))
    add("lookup-canceled", "MotionRecord", record("gripper", phase="CANCELED", reason="revoked"))
    add("lookup-measured-out-of-tolerance", "MotionRecord",
        record(plan=PLAN, measured=mutated(MEASURED, "positions.j1", 0.6)), False)
    add("lookup-measured-names-differ", "MotionRecord",
        record(plan=PLAN, measured=dict(MEASURED, positions={"j1": 0.5, "j3": -0.25})), False)
    add("lookup-executed-without-measured", "MotionRecord", record(plan=PLAN), False)
    add("lookup-succeeded-arm-without-plan", "MotionRecord", record(executed=False, plan_only=True), False)

    add("evidence-positive-arm", "StopEnvelope", envelope())
    add("evidence-positive-arm-gripper", "StopEnvelope", envelope(gripper=True))
    add("evidence-stop-before-fence", "StopEnvelope",
        mutated(envelope(), "roles.system.stop_changed_at.value_ns", "105"), False)
    add("evidence-joint-window-before-stop", "StopEnvelope",
        mutated(envelope(), "roles.joint_motion.window_start", st(119)), False)
    add("evidence-instances-differ", "StopEnvelope",
        mutated(envelope(), "roles.joint_motion.source_instance", "adapter-2"), False)
    add("evidence-other-boot", "StopEnvelope",
        mutated(envelope(), "roles.joint_motion.window_start.clock_domain", "boot-2"), False)
    add("system-role", "SystemRole", SYSTEM)
    add("joint-role", "JointRole", JOINT)
    add("joint-role-seq-inversion", "JointRole", mutated(JOINT, "last_seq", "9"), False)
    add("joint-role-seq-as-number", "JointRole", mutated(JOINT, "first_seq", 10), False)
    add("joint-role-two-samples", "JointRole", dict(JOINT, last_seq="11", samples="2"))
    add("joint-role-one-sample", "JointRole", dict(JOINT, last_seq="10", samples="1"), False)
    add("joint-role-joint-name-with-slash", "JointRole",
        mutated(JOINT, "joint_position_range_rad", {"arm/j1": 0.0005, "arm/j2": 0.0}))
    add("gripper-role", "GripperRole", GRIPPER_ROLE)
    add("gripper-role-failed-stopped", "GripperRole", dict(GRIPPER_ROLE, state="failed", fault="stopped"))
    add("gripper-role-fault-missing", "GripperRole", mutated(GRIPPER_ROLE, "fault", DELETE), False)

    superseded = {"binding": binding(), "simulated": True, "requested_operation_id": "revoke-1",
                  "current_operation_id": "revoke-2", "current_fence_seq": "2", "ack_pending": False}
    add("fence-superseded", "FenceSuperseded", superseded)
    add("fence-superseded-ack-pending", "FenceSuperseded", mutated(superseded, "ack_pending", True), False)
    add("fence-request-revoke", "FenceRequest", revoke_request())
    add("fence-request-retire", "FenceRequest", retire_request())
    add("fence-request-retire-fields-on-revoke", "FenceRequest",
        mutated(revoke_request(), "task_id", "task-1"), False)
    add("revoke-request", "RevokeRequest", revoke_request())
    add("retire-request", "RetireRequest", retire_request())
    add("revoke-receipt", "RevokeReceipt", REVOKE_RECEIPT)
    add("retire-receipt", "RetireReceipt", RETIRE_RECEIPT)
    add("fence-ack-revoke", "FenceAck", fence_ack(revoke_request(), REVOKE_RECEIPT))
    add("fence-ack-retire", "FenceAck", fence_ack(retire_request(), RETIRE_RECEIPT, "2"))
    add("fence-ack-revoke-variant", "FenceAckRevoke", fence_ack(revoke_request(), REVOKE_RECEIPT))
    add("fence-ack-retire-variant", "FenceAckRetire", fence_ack(retire_request(), RETIRE_RECEIPT, "2"))
    add("fence-ack-retire-with-revoke-receipt", "FenceAck", fence_ack(retire_request(), REVOKE_RECEIPT), False)
    add("fence-ack-seq-mismatch", "FenceAck",
        mutated(fence_ack(revoke_request(), REVOKE_RECEIPT), "applied_fence_seq", "2"), False)
    add("fence-ack-receipt-wrong-instance", "FenceAck",
        mutated(fence_ack(revoke_request(), REVOKE_RECEIPT), "receipt.backend_instance", "other"), False)
    add("fence-ack-receipt-wrong-epoch", "FenceAck",
        mutated(fence_ack(revoke_request(), REVOKE_RECEIPT), "receipt.control_epoch", "2"), False)
    add("fence-ack-retire-wrong-motion", "FenceAck",
        mutated(fence_ack(retire_request(), RETIRE_RECEIPT, "2"), "receipt.motion_id", "m2"), False)

    add("rearm-attempt", "RearmAttempt", ATTEMPT)
    add("rearm-deadlines-not-increasing", "RearmAttempt", mutated(ATTEMPT, "D_relay", "200"), False)
    add("rearm-epoch-must-advance", "RearmAttempt", mutated(ATTEMPT, "new_epoch", "1"), False)
    add("rearm-params", "RearmParams", {"attempt": ATTEMPT, "fence": fence_ack(revoke_request(), REVOKE_RECEIPT)})
    add("rearm-result", "RearmResult", {"attempt_id": "attempt-1", "control_epoch": "2", "armed_at_ns": "180"})

    add("describe", "Describe", describe_value())
    add("describe-gripper", "Describe", describe_value(gripper=True))
    add("describe-no-fence-cap", "Describe",
        mutated(describe_value(), "capabilities", ["arm.motion/2", "arm.lease/2", "arm.stop_evidence/2"]), False)
    add("describe-max-motions-below-32", "Describe", mutated(describe_value(), "max_motions", 31), False)

    sample = {"source_id": "arm_joint_state", "source_instance": "adapter", "seq": "5", "sampled_at": st(140)}
    status_sample = dict(sample, source_id="arm_status", seq="6")
    tool_pose = {"position": [0.1, 0.0, 0.5], "orientation": [0.0, 0.0, 0.0, 1.0], "frame": "base", "age_s": 0.04,
                 "sample": sample}
    gripper = {"kind": "gripper", "position": 1.0, "target": 1.0, "id": "g-1", "state": "reached", "fault": None,
               "age_s": 0.1, "sample": status_sample}
    add("sample", "JointSample", sample)
    add("sample-wrong-port", "JointSample", mutated(sample, "source_id", "arm_status"), False)
    add("status-sample", "StatusSample", status_sample)
    add("status-sample-wrong-port", "StatusSample", sample, False)
    add("tool-pose", "ToolPose", tool_pose)
    add("tool-pose-never-received", "ToolPose",
        {"position": None, "orientation": None, "frame": "base", "age_s": None, "sample": None})
    add("tool-pose-without-sample", "ToolPose", mutated(tool_pose, "sample", DELETE), False)
    add("tool-pose-status-sample", "ToolPose", mutated(tool_pose, "sample", status_sample), False)
    add("gripper-state", "GripperState", gripper)
    add("gripper-state-unstamped", "GripperState", mutated(gripper, "sample", None))
    add("gripper-state-position-outside-0-1", "GripperState", dict(gripper, position=1.0000001, target=-0.001))
    add("gripper-state-bad-state", "GripperState", mutated(gripper, "state", "open"), False)
    add("gripper-state-joint-sample", "GripperState", mutated(gripper, "sample", sample), False)
    state = {"binding": binding(), "control_epoch": "1", "latched": False,
             "joints": {"names": ["j1", "j2"], "positions": [0.5, -0.25], "sample": sample},
             "tool_pose": tool_pose, "gripper": gripper, "gate": {"state": "ok"},
             "motions": [record(phase="ACTIVE", reason="executing")]}
    add("state-value", "StateValue", state)
    add("state-value-no-sample", "StateValue", mutated(state, "joints.sample", None))
    add("state-value-no-gripper", "StateValue", mutated(state, "gripper", None))
    add("state-value-joint-name-with-slash", "StateValue", mutated(state, "joints.names", ["arm/j1", "arm/j2"]))
    add("measured-joint-name-with-slash", "Measured", dict(MEASURED, positions={"arm/j1": 0.505, "arm/j2": -0.25}))
    add("state-value-status-joint-sample", "StateValue", mutated(state, "joints.sample", status_sample), False)
    add("state-tool-pose-untyped", "StateValue", mutated(state, "tool_pose", 42), False)
    add("state-gripper-untyped", "StateValue", mutated(state, "gripper", "anything"), False)
    add("state-value-extra-key", "StateValue", mutated(state, "extra", 1), False)

    add("error-refused", "ArmError", {"code": "REFUSED", "detail": "LATCHED"})
    add("error-refused-unknown-detail", "ArmError", {"code": "REFUSED", "detail": "SOMETHING"}, False)
    add("error-refused-without-detail", "ArmError", {"code": "REFUSED"}, False)
    add("error-backend-unconfirmed", "ArmError", {"code": "BACKEND_UNCONFIRMED", "detail": "NO_FENCE_STOP"})
    add("error-backend-unconfirmed-unknown-detail", "ArmError",
        {"code": "BACKEND_UNCONFIRMED", "detail": "LATCHED"}, False)
    add("error-busy-with-detail", "ArmError", {"code": "BUSY", "detail": "arm motion active"})
    add("error-not-found", "ArmError", {"code": "NOT_FOUND"})
    add("error-unknown-code", "ArmError", {"code": "OOPS"}, False)
    add("error-fence-superseded-without-body", "ArmError", {"code": "FENCE_SUPERSEDED"}, False)

    add("request", "ArmRequest", req("describe", {}))
    add("request-health", "ArmRequest", req("health", HEALTH))
    add("request-lookup", "ArmRequest", req("lookup", {"motion_id": "m1"}))
    add("request-renew", "ArmRequest", req("renew", {"binding": binding(), "control_epoch": "1",
                                                     "task_id": "task-1", "motion_id": "m1", "sequence": "2",
                                                     "valid_until_ns": "150"}))
    add("request-cancel", "ArmRequest", req("cancel", {"binding": binding(), "control_epoch": "1",
                                                       "task_id": "task-1", "motion_id": "m1"}))
    add("request-retire", "ArmRequest", req("retire", retire_request()))
    add("request-revoke", "ArmRequest", req("revoke", revoke_request()))
    add("request-evidence", "ArmRequest", req("evidence", {"binding": binding(), "control_epoch": "1",
                                                           "after_fence_seq": "1", "window_ns": "200"}))
    add("request-rearm", "ArmRequest", req("rearm", {"attempt": ATTEMPT,
                                                     "fence": fence_ack(revoke_request(), REVOKE_RECEIPT)}))
    add("request-state", "ArmRequest", req("state", {}))
    add("request-extra-key", "ArmRequest", mutated(req("describe", {}), "extra", 1), False)
    add("request-token-too-long", "ArmRequest", mutated(req("describe", {}), "token", "x" * 8193), False)
    add("request-token-max-length", "ArmRequest", mutated(req("describe", {}), "token", "x" * 8192))
    add("request-empty-token", "ArmRequest", mutated(req("describe", {}), "token", ""), False)
    add("request-unknown-op", "ArmRequest", req("release", {}), False)
    add("request-wrong-protocol", "ArmRequest", mutated(req("describe", {}), "v", "arm-exec/1"), False)
    add("request-params-of-another-op", "ArmRequest", req("lookup", {}), False)
    add("request-evidence-without-epoch", "ArmRequest",
        req("evidence", {"binding": binding(), "after_fence_seq": "1", "window_ns": "200"}), False)

    add("reply-ok", "ArmReply", reply_ok())
    add("reply-ok-with-error", "ArmReply", dict(reply_ok(), error={"code": "BAD_REQUEST"}), False)
    add("reply-error-with-value", "ArmReply", dict(reply_err({"code": "BAD_REQUEST"}), value={}), False)
    add("reply-generic-error", "ArmReply",
        {"v": "arm-exec/2", "id": "invalid", "ok": False, "value": None, "error": {"code": "BAD_REQUEST"}})
    add("reply-evidence-seq-gap", "ArmReply", reply_err({"code": "BACKEND_UNCONFIRMED", "detail": "SEQ_GAP"}))
    add("reply-evidence-adapter-1-1", "ArmReply",
        reply_err({"code": "BACKEND_UNCONFIRMED", "detail": "UNSTAMPED"}))
    add("reply-evidence-stop-not-confirmed", "ArmReply", reply_err({"code": "STOP_PENDING"}))
    add("reply-fence-superseded", "ArmReply", reply_err({"code": "FENCE_SUPERSEDED", "superseded": superseded}))
    return v


def render():
    """The vectors file text and the SHA-256 file texts, from the schema on disk."""
    schema = load_schema(SCHEMA_PATH)
    out = []
    for name, kind, value, valid in build():
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        entry = {"name": name, "kind": kind, "raw": raw, "valid": valid}
        try:
            parsed = parse_strict(raw.encode("utf-8"))
            schema.validate(kind, parsed)
            ok = True
        except WireError:
            ok = False
        if ok != valid:
            raise SystemExit(f"vector {name!r} is declared {'valid' if valid else 'invalid'} but the schema says otherwise")
        if valid:
            entry["canonical"] = canonical(parsed)
        out.append(entry)
    vectors = (json.dumps(out, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    texts = {SCHEMA_PATH.with_name(SCHEMA_PATH.name + ".sha256"): _sha_line(SCHEMA_PATH.read_bytes(), SCHEMA_PATH.name),
             VECTORS_PATH: vectors,
             VECTORS_PATH.with_name(VECTORS_PATH.name + ".sha256"): _sha_line(vectors, VECTORS_PATH.name)}
    return texts


def schema_layout_ok():
    """The schema file is exactly ``json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\\n"``."""
    raw = SCHEMA_PATH.read_bytes()
    obj = json.loads(raw.decode("utf-8"))
    return raw == (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _sha_line(data, name):
    return f"{hashlib.sha256(data).hexdigest()}  {name}\n".encode("ascii")


def main(argv):
    check = argv[1:] == ["--check"]
    if argv[1:] and not check:
        print(__doc__)
        return 2
    layout = schema_layout_ok()
    if not layout:
        print(f"out of date: {SCHEMA_PATH.name} is not in the canonical layout (sorted keys, indent 2)")
    texts = render()
    stale = [p for p, t in texts.items() if not p.exists() or p.read_bytes() != t]
    if check:
        for p in stale:
            print(f"out of date: {p.name}")
        return 1 if stale or not layout else 0
    if not layout:
        return 1
    for p, t in texts.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(t)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
