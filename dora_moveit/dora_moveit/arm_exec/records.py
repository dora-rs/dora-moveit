"""arm-exec/2 motion records: arm_api's ``MotionRecord`` with the arm-exec/2 view of it (docs/ARM_EXEC.md, "Record").

A pure layer: no dora, socket or time; every time is a parameter. The phase is derived on every read:

* an ``override`` (set when arm-exec/2 itself ends the motion: cancel, retire, revoke, lease, deadline, health, gate
  latch, arrival not confirmed) is final;
* otherwise arm_api's state is mirrored, except that an executed motion arm_api ended ``SUCCEEDED`` stays ``ACTIVE``
  (reason ``confirming``) until a stamped sample proves it (``measured``): a success is never reported without proof.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from dora_moveit.arm_api.motions import MotionRecord
from dora_moveit.arm_exec.codec import u64_str


@dataclass
class ExecRecord:
    rec: MotionRecord
    task_id: str
    control_epoch: int
    params_digest: str  # SHA-256 of the canonical dispatch params: a retry with identical params is a lookup
    lease_seq: int
    lease_until_ns: int
    hard_deadline_ns: int  # min(dispatch now + budget_ns, valid_until.value_ns); renew never moves it (B17)
    measured: Optional[dict] = None  # the arm or gripper sample that proved the success
    override: Optional[Tuple[str, str]] = None  # (phase, reason) when arm-exec/2 ended the motion
    confirm_deadline_ns: Optional[int] = None  # arm_api SUCCEEDED seen + ARRIVAL_CONFIRM_S
    dispatched_ns: int = 0  # a proving sample is stamped at or after it
    joint_names: Tuple[str, ...] = ()  # the commandable chain's, in plan order
    revoked_by: Optional[int] = None  # the fence_seq of the revoke that finalized it (authority.MotionView)
    last_renew: Optional[dict] = None  # the params of the last accepted renew (an identical repeat answers again)

    @property
    def motion_id(self) -> str:
        return self.rec.motion_id

    @property
    def resource(self) -> str:
        return self.rec.resource

    @property
    def needs_proof(self) -> bool:
        """An executed motion's success counts only with a ``measured`` sample (R2.3, R2.5)."""
        return self.rec.executed and not self.rec.plan_only

    @property
    def awaiting_proof(self) -> bool:
        return (self.override is None and self.rec.state == "SUCCEEDED" and self.needs_proof
                and self.measured is None)

    def phase_reason(self) -> Tuple[str, str]:
        if self.override is not None:
            return self.override
        rec = self.rec
        if rec.state == "ACTIVE":
            return "ACTIVE", rec.phase
        if self.awaiting_proof:
            return "ACTIVE", "confirming"
        return rec.state, rec.reason

    @property
    def active(self) -> bool:
        return self.phase_reason()[0] == "ACTIVE"

    def final_joints(self) -> Optional[Dict[str, float]]:
        plan = self.rec.plan
        if plan is None or len(plan["final_joints"]) != len(self.joint_names):
            return None
        return dict(zip(self.joint_names, plan["final_joints"]))

    def as_wire(self, backend_instance: str) -> dict:
        """The ``MotionRecord`` value: ``plan`` for an arm motion that planned (``final_joints`` keyed by joint
        name), ``measured`` only on a ``SUCCEEDED`` record."""
        phase, reason = self.phase_reason()
        rec = self.rec
        out = {"motion_id": rec.motion_id, "task_id": self.task_id, "resource": rec.resource,
               "control_epoch": u64_str(self.control_epoch), "backend_instance": backend_instance, "phase": phase,
               "reason": reason, "plan_only": rec.plan_only, "executed": rec.executed}
        final = self.final_joints()
        if rec.resource == "arm" and final is not None:
            plan = rec.plan
            out["plan"] = {"duration_s": plan["duration_s"], "points": plan["points"],
                           "max_joint_change_rad": plan["max_joint_change_rad"], "final_joints": final}
        if phase == "SUCCEEDED" and self.measured is not None:
            out["measured"] = self.measured
        return out
