"""Authority of one stop domain: epoch, latch, fences, health, leases and rearm (Design "Authority state").

The tests follow the Design row by row, in its order: "Binding and scope", the Authority table, the receipt rules
and the Rearm order 1-11, then ``max_pending``. Every request a test builds and every value the authority returns
is validated against its schema kind.
"""

import ast
import copy
from dataclasses import dataclass
from typing import Optional

import pytest

from dora_moveit.arm_exec import SCHEMA_PATH
from dora_moveit.arm_exec import authority as authority_module
from dora_moveit.arm_exec.authority import UNCONFIRMED_DETAILS, Authority, FenceInfo
from dora_moveit.arm_exec.codec import load_schema, u64_str
from dora_moveit.arm_exec.config import ArmExecConfig
from dora_moveit.arm_exec.samples import Verdict

SCHEMA = load_schema(SCHEMA_PATH)

INSTANCE = "inst0123456789ab"
INST8 = "inst0123"
NOW = 1_000_000
HEALTH_TTL = 1_000
LEASE_TTL = 500
GATE_OK = {"latched": False, "latch_reason": None}
GATE_LATCHED = {"latched": True, "latch_reason": "estop"}
SYSTEM_PENDING = Verdict("pending", "STOP_PENDING", None)


def binding(**over):
    b = {"robot_id": "robot-1", "boot_id": "boot-0001", "backend_instance": INSTANCE,
         "resources": ["arm", "gripper"]}
    b.update(over)
    SCHEMA.validate("Binding", b)
    return b


def config(**over):
    values = dict(protocol="arm-exec/2", port=19990, token="synthetic-token", robot_id="robot-1",
                  resources=["arm", "gripper"], simulated=True, max_pending=16, max_motions=32,
                  health_max_ttl_ns=HEALTH_TTL, lease_max_ttl_ns=LEASE_TTL)
    values.update(over)
    return ArmExecConfig(**values)


def new_authority(**over):
    return Authority(config(**over), binding())


@dataclass
class Motion:  # satisfies authority.MotionView
    motion_id: str
    task_id: str
    resource: str
    active: bool
    revoked_by: Optional[int] = None
    needs_proof: bool = True  # executed and not plan only


class Calls:
    """The server's callbacks, recorded in call order."""

    def __init__(self):
        self.log = []

    def stop(self, stop_id):
        self.log.append(("stop", stop_id))

    def finalize_all(self, reason):
        self.log.append(("finalize", reason))


# ---- request builders (each validated against its kind) --------------------


def revoke_req(op="rv-1", rev=1, epoch=1, **over):
    req = {"binding": binding(), "simulated": True, "operation_id": op, "control_epoch": u64_str(epoch),
           "kind": "revoke", "stop_revision": u64_str(rev)}
    req.update(over)
    SCHEMA.validate("RevokeRequest", req)
    SCHEMA.validate("FenceRequest", req)
    return req


def retire_req(op="rt-1", task="task-1", motion="m-arm", epoch=2, **over):
    req = {"binding": binding(), "simulated": True, "operation_id": op, "control_epoch": u64_str(epoch),
           "kind": "retire", "task_id": task, "motion_id": motion}
    req.update(over)
    SCHEMA.validate("RetireRequest", req)
    SCHEMA.validate("FenceRequest", req)
    return req


def pulse(seq=1, issued=NOW, until=NOW + HEALTH_TTL // 2, **over):
    p = {"binding": binding(), "simulated": True, "sequence": u64_str(seq), "issued_at_ns": u64_str(issued),
         "valid_until_ns": u64_str(until)}
    p.update(over)
    SCHEMA.validate("HealthPulse", p)
    return p


def attempt(attempt_id="a-1", expected=1, new=2, rev=1, d_adapter=NOW + 100, **over):
    att = {"binding": binding(), "simulated": True, "attempt_id": attempt_id, "expected_epoch": u64_str(expected),
           "new_epoch": u64_str(new), "stop_revision": u64_str(rev), "reason": "synthetic rearm",
           "D_adapter": u64_str(d_adapter), "D_relay": u64_str(d_adapter + 100),
           "D_provider": u64_str(d_adapter + 200)}
    att.update(over)
    SCHEMA.validate("RearmAttempt", att)
    return att


def rearm_params(att, fence):
    params = {"attempt": att, "fence": fence}
    SCHEMA.validate("RearmParams", params)
    return params


# ---- value checks -----------------------------------------------------------


def check_ack(reply, kind):
    assert "code" not in reply, reply
    SCHEMA.validate("FenceAck", reply)
    SCHEMA.validate("FenceAckRevoke" if kind == "revoke" else "FenceAckRetire", reply)
    return reply


def check_error(reply, code, detail=None):
    SCHEMA.validate("ArmError", reply)
    assert reply["code"] == code, reply
    if detail is not None:
        assert reply.get("detail") == detail, reply
    if code == "FENCE_SUPERSEDED":
        SCHEMA.validate("FenceSuperseded", reply["superseded"])
    return reply


def check_health_ok(reply):
    assert reply == {}, reply
    SCHEMA.validate("EmptyParams", reply)


def check_rearmed(reply):
    assert "code" not in reply, reply
    SCHEMA.validate("RearmResult", reply)
    return reply


def system_ok(fence):
    """A positive system role for this fence's stop, shaped as SampleStore.system_role builds it."""
    t = {"value_ns": u64_str(NOW + 1), "uncertainty_ns": "0", "clock_domain": "boot-0001"}
    role = {"source_id": "arm_status", "source_instance": "adapter-1", "seq": "7", "sampled_at": t,
            "stop_id": f"arm-exec:f{fence['fence_seq']}:{INST8}", "stop_state": "confirmed", "stop_changed_at": t}
    SCHEMA.validate("SystemRole", role)
    return Verdict("ok", None, role)


def superseded(requested, current, current_seq):
    return {"binding": binding(), "simulated": True, "requested_operation_id": requested,
            "current_operation_id": current, "current_fence_seq": u64_str(current_seq), "ack_pending": False}


# ---- scenario helpers -------------------------------------------------------


def healthy(a, seq=1, now=NOW):
    check_health_ok(a.health(pulse(seq, issued=now, until=now + HEALTH_TTL // 2), now))


def do_revoke(a, op="rv-1", rev=1, epoch=None, now=NOW, calls=None):
    calls = calls or Calls()
    req = revoke_req(op, rev, a.control_epoch if epoch is None else epoch)
    return check_ack(a.revoke(req, now, calls.stop, calls.finalize_all), "revoke")


def armed(a=None, now=NOW, rev=1):
    """Health 1, revoke rv-1 (fence 1), rearm a-1 to epoch 2: the domain is armed."""
    a = a or new_authority()
    healthy(a, now=now)
    ack = do_revoke(a, rev=rev, now=now)
    check_rearmed(a.rearm(rearm_params(attempt("a-1", 1, 2, rev, now + 100), ack), now, GATE_OK, system_ok(ack)))
    assert not a.latched and not a.needs_revoke and a.control_epoch == 2
    return a, ack


# =============================================================================
# Binding and scope
# =============================================================================


def test_scope_matching_binding_and_epoch_is_none():
    a = new_authority()
    assert a.check_scope({"binding": binding(), "control_epoch": "1"}) is None
    assert a.check_scope(revoke_req()) is None


@pytest.mark.parametrize("field,value", [("robot_id", "robot-2"), ("boot_id", "boot-0002"),
                                         ("backend_instance", "inst-other"), ("resources", ["arm"])])
def test_scope_binding_not_equal_is_backend_identity(field, value):
    a = new_authority()
    check_error(a.check_scope({"binding": binding(**{field: value}), "control_epoch": "1"}), "BACKEND_IDENTITY")
    check_error(a.check_scope(revoke_req(binding=binding(**{field: value})), revoke=True), "BACKEND_IDENTITY")


def test_scope_simulated_differs_is_backend_identity():
    a = new_authority()
    check_error(a.check_scope(revoke_req(simulated=False), revoke=True), "BACKEND_IDENTITY")
    check_error(new_authority(simulated=False).check_scope(revoke_req()), "BACKEND_IDENTITY")


def test_scope_epoch_not_equal_is_backend_identity():
    a, _ = armed()  # epoch 2
    for epoch in ("1", "3"):
        check_error(a.check_scope({"binding": binding(), "control_epoch": epoch}), "BACKEND_IDENTITY")
    assert a.check_scope({"binding": binding(), "control_epoch": "2"}) is None


def test_scope_revoke_accepts_any_epoch_not_above_the_current():
    a, _ = armed()  # epoch 2
    assert a.check_scope(revoke_req(epoch=1), revoke=True) is None
    assert a.check_scope(revoke_req(epoch=2), revoke=True) is None
    check_error(a.check_scope(revoke_req(epoch=3), revoke=True), "BACKEND_IDENTITY")


def test_scope_without_an_epoch_is_backend_identity():
    """Every op that goes through check_scope carries control_epoch; health and rearm check their own scope (B12)."""
    check_error(new_authority().check_scope({"binding": binding()}), "BACKEND_IDENTITY")


# =============================================================================
# Authority state
# =============================================================================


def test_start_latched_needs_revoke():
    a = new_authority()
    assert (a.control_epoch, a.latched, a.needs_revoke, a.fence_seq) == (1, True, True, 0)
    assert a.stop_revision is None and a.health_until is None
    assert a.latest_revoke() is None and a.fence(1) is None
    # nothing positive before revoke, evidence and rearm: a rearm on a fresh domain needs a revoke first
    fake_fence = check_ack(Authority(config(), binding()).revoke(revoke_req(), NOW, Calls().stop,
                                                                 Calls().finalize_all), "revoke")
    healthy(a)
    reply = a.rearm(rearm_params(attempt(), fake_fence), NOW, GATE_OK, system_ok(fake_fence))
    check_error(reply, "REFUSED", "REVOKE_REQUIRED")
    assert a.latched and a.control_epoch == 1


def test_stop_ids_carry_kind_counter_and_inst8():
    a, _ = armed()
    assert a.fence(1).stop_id == f"arm-exec:f1:{INST8}"
    assert [a.next_stop_id("c"), a.next_stop_id("c"), a.next_stop_id("l")] == \
        [f"arm-exec:c1:{INST8}", f"arm-exec:c2:{INST8}", f"arm-exec:l1:{INST8}"]
    assert a.on_tick(NOW + HEALTH_TTL, False, {}) == [("health", f"arm-exec:h1:{INST8}")]
    with pytest.raises(ValueError):
        a.next_stop_id("f")  # fence stop ids follow fence_seq


# =============================================================================
# revoke (new operation_id)
# =============================================================================


def test_revoke_fences_stops_finalizes_and_latches():
    a, _ = armed()
    calls = Calls()
    req = revoke_req("rv-2", rev=3, epoch=2)
    ack = check_ack(a.revoke(req, NOW + 50, calls.stop, calls.finalize_all), "revoke")
    stop_id = f"arm-exec:f2:{INST8}"
    assert calls.log == [("stop", stop_id), ("finalize", "revoked")]  # the stop goes first, then the motions end
    assert (a.fence_seq, a.latched, a.needs_revoke, a.stop_revision) == (2, True, False, 3)
    assert ack == {"request": req,
                   "receipt": {"robot_id": "robot-1", "backend_instance": INSTANCE, "control_epoch": "2",
                               "resources": ["arm", "gripper"], "revoked": True},
                   "fence_seq": "2", "applied_fence_seq": "2", "ack_at_ns": u64_str(NOW + 50)}
    assert a.fence(2) == FenceInfo(ack, stop_id, "revoke")
    assert a.latest_revoke() == FenceInfo(ack, stop_id, "revoke")


def test_revoke_older_stop_revision_is_fence_superseded():
    a = new_authority()
    do_revoke(a, "rv-1", rev=5)
    calls = Calls()
    reply = a.revoke(revoke_req("rv-2", rev=4), NOW + 1, calls.stop, calls.finalize_all)
    check_error(reply, "FENCE_SUPERSEDED")
    assert reply["superseded"] == superseded("rv-2", "rv-1", 1)
    assert calls.log == [] and a.fence_seq == 1 and a.stop_revision == 5 and a.fence(2) is None


def test_revoke_equal_stop_revision_is_a_new_fence():
    a = new_authority()
    do_revoke(a, "rv-1", rev=5)
    ack = do_revoke(a, "rv-2", rev=5)
    assert ack["fence_seq"] == "2" and a.latest_revoke().ack == ack


def test_revoke_epoch_below_current_is_accepted():
    a, _ = armed()  # epoch 2
    calls = Calls()
    ack = check_ack(a.revoke(revoke_req("rv-2", rev=1, epoch=1), NOW, calls.stop, calls.finalize_all), "revoke")
    assert ack["receipt"]["control_epoch"] == "1" and ack["fence_seq"] == "2"
    assert calls.log == [("stop", f"arm-exec:f2:{INST8}"), ("finalize", "revoked")]
    assert a.latched and a.control_epoch == 2


def test_revoke_epoch_above_current_is_backend_identity():
    a = new_authority()
    calls = Calls()
    check_error(a.revoke(revoke_req(epoch=2), NOW, calls.stop, calls.finalize_all), "BACKEND_IDENTITY")
    assert calls.log == [] and a.fence_seq == 0


def test_revoke_whose_stop_raises_leaves_the_domain_latched_and_needing_a_revoke():
    a, _ = armed()

    def failing_stop(stop_id):
        raise OSError("driver down")

    with pytest.raises(OSError):
        a.revoke(revoke_req("rv-2", epoch=2), NOW, failing_stop, Calls().finalize_all)
    assert a.latched and a.needs_revoke and a.fence(2) is None and a.latest_revoke().ack["fence_seq"] == "1"


# =============================================================================
# retire (new operation_id)
# =============================================================================


def test_retire_unknown_motion_is_not_found():
    a, _ = armed()
    calls = Calls()
    check_error(a.retire(retire_req(), NOW, None, calls.stop), "NOT_FOUND")
    assert calls.log == [] and a.fence_seq == 1


def test_retire_motion_of_another_task_is_not_found():
    a, _ = armed()
    calls = Calls()
    check_error(a.retire(retire_req(task="task-2"), NOW, Motion("m-arm", "task-1", "arm", True), calls.stop),
                "NOT_FOUND")
    check_error(a.retire(retire_req(motion="m-other"), NOW, Motion("m-arm", "task-1", "arm", True), calls.stop),
                "NOT_FOUND")
    assert calls.log == [] and a.fence_seq == 1


def test_retire_active_motion_sends_a_fence_stop_and_does_not_latch():
    a, _ = armed()
    calls = Calls()
    req = retire_req()
    ack = check_ack(a.retire(req, NOW + 7, Motion("m-arm", "task-1", "arm", True), calls.stop), "retire")
    stop_id = f"arm-exec:f2:{INST8}"
    assert calls.log == [("stop", stop_id)]
    assert ack == {"request": req,
                   "receipt": {"robot_id": "robot-1", "backend_instance": INSTANCE, "control_epoch": "2",
                               "resource": "arm", "task_id": "task-1", "motion_id": "m-arm", "retired": True},
                   "fence_seq": "2", "applied_fence_seq": "2", "ack_at_ns": u64_str(NOW + 7)}
    assert a.fence(2) == FenceInfo(ack, stop_id, "retire")
    assert (a.fence_seq, a.latched, a.needs_revoke) == (2, False, False)
    assert a.latest_revoke().ack["fence_seq"] == "1"  # a retire is never the revoke a rearm cites


def test_retire_final_motion_sends_no_stop():
    """Review Focus 4: the arm task already ended while the gripper closes; the retire sends no stop, so the gripper
    motion continues; the fence is recorded without a stop id (its evidence answers NO_FENCE_STOP, Q1). Settle
    stop: an ACTIVE motion anywhere in the stop domain keeps this answer for an executed motion too."""
    a, _ = armed()
    calls = Calls()
    arm_motion = Motion("m-arm", "task-1", "arm", active=False)
    gripper_motion = Motion("m-grip", "task-2", "gripper", active=True)
    ack = check_ack(a.retire(retire_req(), NOW, arm_motion, calls.stop, any_active=True), "retire")
    assert calls.log == []  # no stop: the gripper motion continues
    assert gripper_motion.active
    assert a.fence(2) == FenceInfo(ack, None, "retire")
    assert ack["receipt"]["resource"] == "arm" and ack["fence_seq"] == "2"
    assert (a.fence_seq, a.latched, a.needs_revoke) == (2, False, False)


def test_retire_without_the_domain_state_keeps_the_2_0_answer():
    """A caller that does not say whether the stop domain is idle gets no settle stop (the earlier answer)."""
    a, _ = armed()
    calls = Calls()
    ack = check_ack(a.retire(retire_req(), NOW, Motion("m-arm", "task-1", "arm", False), calls.stop), "retire")
    assert calls.log == [] and a.fence(2) == FenceInfo(ack, None, "retire")


def test_retire_final_executed_motion_in_an_idle_domain_sends_a_settle_stop():
    """Settle stop: an ended executed motion (SUCCEEDED, ABORTED or CANCELED alike: the authority sees only that
    it ended) and nothing ACTIVE in the stop domain: the retire's fence stop is sent, so its evidence is positive."""
    a, _ = armed()
    calls = Calls()
    req = retire_req()
    ack = check_ack(a.retire(req, NOW + 7, Motion("m-arm", "task-1", "arm", False), calls.stop, any_active=False),
                    "retire")
    stop_id = f"arm-exec:f2:{INST8}"
    assert calls.log == [("stop", stop_id)]
    assert ack == {"request": req,
                   "receipt": {"robot_id": "robot-1", "backend_instance": INSTANCE, "control_epoch": "2",
                               "resource": "arm", "task_id": "task-1", "motion_id": "m-arm", "retired": True},
                   "fence_seq": "2", "applied_fence_seq": "2", "ack_at_ns": u64_str(NOW + 7)}
    assert a.fence(2) == FenceInfo(ack, stop_id, "retire")
    assert (a.fence_seq, a.latched, a.needs_revoke) == (2, False, False)
    assert a.latest_revoke().ack["fence_seq"] == "1"


def test_retire_final_plan_only_motion_sends_no_stop_in_an_idle_domain():
    """Nothing moved (plan only, or never executed): no settle stop; its evidence stays NO_FENCE_STOP."""
    a, _ = armed()
    calls = Calls()
    motion = Motion("m-arm", "task-1", "arm", False, needs_proof=False)
    ack = check_ack(a.retire(retire_req(), NOW, motion, calls.stop, any_active=False), "retire")
    assert calls.log == [] and a.fence(2) == FenceInfo(ack, None, "retire")


def test_retire_settle_stop_replay_sends_no_second_stop():
    a, _ = armed()
    calls = Calls()
    motion = Motion("m-arm", "task-1", "arm", False)
    ack = check_ack(a.retire(retire_req(), NOW, motion, calls.stop, any_active=False), "retire")
    assert a.retire(retire_req(), NOW + 5, motion, calls.stop, any_active=False) == ack
    assert calls.log == [("stop", f"arm-exec:f2:{INST8}")] and a.fence_seq == 2


def test_retire_whose_settle_stop_raises_latches_and_needs_a_revoke():
    a, _ = armed()

    def failing_stop(stop_id):
        raise OSError("driver down")

    with pytest.raises(OSError):
        a.retire(retire_req(), NOW, Motion("m-arm", "task-1", "arm", False), failing_stop, any_active=False)
    assert a.latched and a.needs_revoke and a.fence(2) is None


def test_retire_after_revoke_is_fence_superseded():
    a, _ = armed()
    do_revoke(a, "rv-2", rev=2, calls=Calls())  # fence 2 finalized m-arm
    revoked = Motion("m-arm", "task-1", "arm", active=False, revoked_by=2)
    calls = Calls()
    reply = check_error(a.retire(retire_req("rt-1"), NOW, revoked, calls.stop), "FENCE_SUPERSEDED")
    assert reply["superseded"] == superseded("rt-1", "rv-2", 2)
    # still superseded after the domain was re-armed on that revoke (not latched any more)
    f2 = a.latest_revoke().ack
    check_rearmed(a.rearm(rearm_params(attempt("a-2", 2, 3, 2), f2), NOW, GATE_OK, system_ok(f2)))
    reply = check_error(a.retire(retire_req("rt-2", epoch=3), NOW, revoked, calls.stop), "FENCE_SUPERSEDED")
    assert reply["superseded"] == superseded("rt-2", "rv-2", 2)
    assert calls.log == [] and a.fence_seq == 2


def test_retire_while_latched_is_fence_superseded():
    a, _ = armed()
    assert a.on_tick(NOW + HEALTH_TTL, False, {})[0][0] == "health"  # health lapse latches
    calls = Calls()
    reply = check_error(a.retire(retire_req(), NOW, Motion("m-arm", "task-1", "arm", False), calls.stop),
                        "FENCE_SUPERSEDED")
    assert reply["superseded"] == superseded("rt-1", "rv-1", 1)
    assert calls.log == [] and a.fence_seq == 1


def test_retire_whose_stop_raises_latches_and_needs_a_revoke():
    a, _ = armed()

    def failing_stop(stop_id):
        raise OSError("driver down")

    with pytest.raises(OSError):
        a.retire(retire_req(), NOW, Motion("m-arm", "task-1", "arm", True), failing_stop)
    assert a.latched and a.needs_revoke and a.fence(2) is None


def test_stop_failed_latches_and_needs_a_revoke_before_a_rearm():
    """The server's cancel or failed-dispatch stop raised: as a retire whose stop raises, the domain latches and needs
    a revoke, so only revoke, evidence and rearm arm it again."""
    a, ack1 = armed()
    a.stop_failed()
    assert a.latched and a.needs_revoke and a.control_epoch == 2
    check_error(a.rearm(rearm_params(attempt("a-2", 2, 3, 1), ack1), NOW, GATE_OK, system_ok(ack1)),
                "REFUSED", "REVOKE_REQUIRED")
    ack2 = do_revoke(a, op="rv-2", rev=2)
    assert a.latched and not a.needs_revoke
    check_rearmed(a.rearm(rearm_params(attempt("a-3", 2, 3, 2), ack2), NOW, GATE_OK, system_ok(ack2)))
    assert not a.latched and a.control_epoch == 3


# =============================================================================
# same operation_id again
# =============================================================================


def test_revoke_same_operation_id_identical_params_returns_the_original_ack():
    a = new_authority()
    first = do_revoke(a, "rv-1", rev=1, now=NOW)
    calls = Calls()
    again = check_ack(a.revoke(revoke_req("rv-1", rev=1), NOW + 99, calls.stop, calls.finalize_all), "revoke")
    assert again == first and calls.log == [] and a.fence_seq == 1


def test_revoke_same_operation_id_different_params_is_operation_conflict():
    a = new_authority()
    do_revoke(a, "rv-1", rev=1)
    calls = Calls()
    check_error(a.revoke(revoke_req("rv-1", rev=2), NOW, calls.stop, calls.finalize_all),
                "REFUSED", "OPERATION_CONFLICT")
    assert calls.log == [] and a.fence_seq == 1 and a.stop_revision == 1


def test_retire_same_operation_id_identical_params_returns_the_original_ack():
    a, _ = armed()
    first = check_ack(a.retire(retire_req(), NOW, Motion("m-arm", "task-1", "arm", True), Calls().stop), "retire")
    calls = Calls()
    again = a.retire(retire_req(), NOW + 99, Motion("m-arm", "task-1", "arm", False), calls.stop)
    assert check_ack(again, "retire") == first and calls.log == [] and a.fence_seq == 2


def test_retire_same_operation_id_different_params_is_operation_conflict():
    a, _ = armed()
    check_ack(a.retire(retire_req(), NOW, Motion("m-arm", "task-1", "arm", False), Calls().stop), "retire")
    calls = Calls()
    reply = a.retire(retire_req(motion="m-grip", task="task-2"), NOW,
                     Motion("m-grip", "task-2", "gripper", True), calls.stop)
    check_error(reply, "REFUSED", "OPERATION_CONFLICT")
    assert calls.log == [] and a.fence_seq == 2


def test_revoke_and_retire_share_the_operation_ids():
    a, _ = armed()  # rv-1 is fence 1
    calls = Calls()
    check_error(a.retire(retire_req(op="rv-1"), NOW, Motion("m-arm", "task-1", "arm", True), calls.stop),
                "REFUSED", "OPERATION_CONFLICT")
    assert calls.log == [] and a.fence_seq == 1


# =============================================================================
# health
# =============================================================================


def test_health_accepts_a_fresh_pulse_and_sets_health_until():
    a = new_authority()
    check_health_ok(a.health(pulse(1, issued=NOW, until=NOW + HEALTH_TTL), NOW))  # TTL exactly the maximum
    assert a.health_until == NOW + HEALTH_TTL
    check_health_ok(a.health(pulse(2, issued=NOW + 10, until=NOW + 20), NOW + 10))
    assert a.health_until == NOW + 20


def test_health_scope_is_binding_and_simulated():
    a = new_authority()
    check_error(a.health(pulse(binding=binding(boot_id="boot-0002")), NOW), "BACKEND_IDENTITY")
    check_error(a.health(pulse(simulated=False), NOW), "BACKEND_IDENTITY")
    assert a.health_until is None


def test_health_ttl_above_the_maximum_is_refused():
    a = new_authority()
    check_error(a.health(pulse(1, issued=NOW, until=NOW + HEALTH_TTL + 1), NOW), "REFUSED", "HEALTH")
    assert a.health_until is None


@pytest.mark.parametrize("issued,until,now", [
    (NOW + 1, NOW + 100, NOW),  # issued in the future
    (NOW - 100, NOW, NOW),  # now == valid_until_ns
    (NOW - 100, NOW - 1, NOW),  # already expired
])
def test_health_outside_its_window_is_refused(issued, until, now):
    a = new_authority()
    check_error(a.health(pulse(1, issued=issued, until=until), now), "REFUSED", "HEALTH")
    assert a.health_until is None


def test_health_old_sequence_is_refused():
    a = new_authority()
    healthy(a, seq=5)
    until = a.health_until
    check_error(a.health(pulse(4, issued=NOW, until=NOW + 900), NOW), "REFUSED", "HEALTH")
    assert a.health_until == until


def test_health_repeat_with_identical_content_answers_again():
    a = new_authority()
    p = pulse(3, issued=NOW, until=NOW + 400)
    check_health_ok(a.health(p, NOW))
    check_health_ok(a.health(copy.deepcopy(p), NOW + 10))
    assert a.health_until == NOW + 400
    check_error(a.health(pulse(3, issued=NOW, until=NOW + 401), NOW + 10), "REFUSED", "HEALTH")
    assert a.health_until == NOW + 400


def test_health_refusal_does_not_consume_the_sequence():
    a = new_authority()
    check_error(a.health(pulse(1, issued=NOW, until=NOW + HEALTH_TTL + 1), NOW), "REFUSED", "HEALTH")
    check_health_ok(a.health(pulse(1, issued=NOW, until=NOW + 10), NOW))


def test_health_never_clears_a_latch():
    a = new_authority()
    do_revoke(a)
    healthy(a, seq=1)
    healthy(a, seq=2)
    assert a.latched and a.control_epoch == 1


# =============================================================================
# health lapses (tick, armed, now >= health_until)
# =============================================================================


def test_health_lapse_latches_and_sets_needs_revoke():
    a, _ = armed()  # health_until = NOW + HEALTH_TTL // 2
    until = a.health_until
    assert a.on_tick(until - 1, False, {}) == []
    assert not a.latched
    assert a.on_tick(until, False, {}) == [("health", f"arm-exec:h1:{INST8}")]
    assert a.latched and a.needs_revoke and a.control_epoch == 2
    assert a.on_tick(until + 1, False, {}) == []  # one stop per lapse


def test_health_lapse_only_while_armed():
    a = new_authority()
    assert a.on_tick(NOW, False, {}) == []  # latched from the start, no health: nothing to stop
    do_revoke(a)
    assert a.on_tick(NOW + 10 * HEALTH_TTL, False, {}) == []
    assert a.latched and not a.needs_revoke  # the revoke still stands


# =============================================================================
# lease lapses (tick, now >= a motion's lease_until)
# =============================================================================


def test_lease_lapse_aborts_one_motion_and_does_not_latch():
    a, _ = armed()
    actions = a.on_tick(NOW + 10, False, {"m-arm": NOW + 10, "m-grip": NOW + 11})
    assert actions == [("lease", "m-arm")]
    assert (a.latched, a.needs_revoke, a.control_epoch) == (False, False, 2)


def test_lease_lapses_come_in_deadline_order():
    a, _ = armed()
    assert a.on_tick(NOW + 20, False, {"m-b": NOW + 20, "m-a": NOW + 5}) == [("lease", "m-a"), ("lease", "m-b")]


def test_lease_ok_first_sequence_and_window():
    a = new_authority()
    assert a.lease_ok(1, NOW + 1, None, NOW)
    assert a.lease_ok(1, NOW + LEASE_TTL, None, NOW)
    assert not a.lease_ok(1, NOW + LEASE_TTL + 1, None, NOW)
    assert not a.lease_ok(1, NOW, None, NOW)
    assert not a.lease_ok(2, NOW + 1, None, NOW)  # dispatch: sequence "1"


def test_lease_ok_renew_needs_the_next_sequence():
    a = new_authority()
    assert a.lease_ok(4, NOW + 100, 3, NOW)
    assert not a.lease_ok(3, NOW + 100, 3, NOW)
    assert not a.lease_ok(5, NOW + 100, 3, NOW)
    assert not a.lease_ok(4, NOW + LEASE_TTL + 1, 3, NOW)


# =============================================================================
# hard deadline passes (tick, now >= a motion's hard_deadline_ns; Ruling B17)
# =============================================================================


def test_deadline_passed_is_a_deadline_action_and_does_not_latch():
    a, _ = armed()
    leases, deadlines = {"m-arm": NOW + 400}, {"m-arm": NOW + 10}
    assert a.on_tick(NOW + 9, False, leases, deadlines) == []
    assert a.on_tick(NOW + 10, False, leases, deadlines) == [("deadline", "m-arm")]  # the lease is still alive
    assert (a.latched, a.needs_revoke, a.control_epoch) == (False, False, 2)


def test_deadline_or_lease_the_earlier_fires_and_a_tie_is_the_deadline():
    a, _ = armed()
    leases = {"m-a": NOW + 20, "m-b": NOW + 40, "m-c": NOW + 30}
    deadlines = {"m-a": NOW + 30, "m-b": NOW + 10, "m-c": NOW + 30}
    assert a.on_tick(NOW + 50, False, leases, deadlines) == [("deadline", "m-b"), ("lease", "m-a"),
                                                              ("deadline", "m-c")]


def test_deadline_comes_after_a_health_lapse_in_one_tick():
    a, _ = armed()
    until = a.health_until
    assert a.on_tick(until, False, {"m-arm": until + 400}, {"m-arm": until}) == [
        ("health", f"arm-exec:h1:{INST8}"), ("deadline", "m-arm")]


def test_on_tick_without_deadlines_is_the_lease_rule():
    a, _ = armed()
    assert a.on_tick(NOW + 10, False, {"m-arm": NOW + 10}) == [("lease", "m-arm")]
    assert a.on_tick(NOW + 10, False, {}, {}) == []


def test_deadline_stop_ids_count_from_one():
    a, _ = armed()
    assert [a.next_stop_id("d"), a.next_stop_id("d")] == [f"arm-exec:d1:{INST8}", f"arm-exec:d2:{INST8}"]


# =============================================================================
# public helpers the server uses
# =============================================================================


def test_health_current_is_now_below_health_until():
    a = new_authority()
    assert not a.health_current(NOW)
    healthy(a)
    assert a.health_current(a.health_until - 1) and not a.health_current(a.health_until)


def test_superseded_names_the_latest_revoke():
    a = new_authority()
    check_error(a.superseded("ev-1"), "REFUSED", "LATCHED")  # no revoke to name
    do_revoke(a, "rv-1")
    do_revoke(a, "rv-2")
    err = check_error(a.superseded("rv-1"), "FENCE_SUPERSEDED")
    assert err["superseded"] == superseded("rv-1", "rv-2", 2)


# =============================================================================
# arm_api gate observed latched
# =============================================================================


def test_gate_latched_observed_latches_and_sets_needs_revoke():
    a, _ = armed()
    assert a.on_tick(NOW + 1, True, {}) == []  # arm_api settles the motions (CANCELED estop); no stop of ours
    assert a.latched and a.needs_revoke


def test_revoke_while_the_estop_is_held_stays_voided_after_the_release():
    """Ruling: a revoke taken while the operator estop is held is voided; the gateway revokes again after release."""
    a, _ = armed()
    assert a.on_tick(NOW + 1, True, {}) == []  # operator estop held
    calls = Calls()
    f2 = do_revoke(a, "rv-2", rev=2, calls=calls)  # still a fence: it stops and acknowledges
    assert calls.log == [("stop", f"arm-exec:f2:{INST8}"), ("finalize", "revoked")]
    assert a.latched and a.needs_revoke  # but not the fresh fence a rearm needs
    assert a.on_tick(NOW + 2, False, {}) == []  # release lands before any later tick sees the latch
    reply = a.rearm(rearm_params(attempt("a-2", 2, 3, 2), f2), NOW + 2, GATE_OK, system_ok(f2))
    check_error(reply, "REFUSED", "REVOKE_REQUIRED")
    assert a.latched and a.control_epoch == 2
    f3 = do_revoke(a, "rv-3", rev=2)  # revoked again after the release
    assert not a.needs_revoke
    check_rearmed(a.rearm(rearm_params(attempt("a-3", 2, 3, 2), f3), NOW + 3, GATE_OK, system_ok(f3)))
    assert not a.latched and a.control_epoch == 3


def test_revoke_while_a_rearm_saw_the_estop_held_stays_voided():
    a, f1 = armed()
    check_error(a.rearm(rearm_params(attempt("a-2", 2, 3), f1), NOW, GATE_LATCHED, system_ok(f1)), "ESTOP_ACTIVE")
    f2 = do_revoke(a, "rv-2", rev=2)
    assert a.needs_revoke
    check_error(a.rearm(rearm_params(attempt("a-3", 2, 3, 2), f2), NOW, GATE_OK, system_ok(f2)),
                "REFUSED", "REVOKE_REQUIRED")


def test_revoke_after_a_released_tick_clears_needs_revoke():
    a, _ = armed()
    a.on_tick(NOW + 1, True, {})
    a.on_tick(NOW + 2, False, {})  # the gate was seen released before the revoke
    f2 = do_revoke(a, "rv-2", rev=2)
    assert a.latched and not a.needs_revoke
    check_rearmed(a.rearm(rearm_params(attempt("a-2", 2, 3, 2), f2), NOW + 2, GATE_OK, system_ok(f2)))
    assert not a.latched and a.control_epoch == 3


def test_gate_still_latched_on_a_later_tick_voids_a_revoke():
    a, _ = armed()  # the gate was last seen released: this revoke counts until a tick sees the latch
    do_revoke(a, "rv-2", rev=2)
    assert not a.needs_revoke
    a.on_tick(NOW + 2, True, {})
    assert a.needs_revoke


# =============================================================================
# rearm
# =============================================================================


def test_rearm_needs_revoke_after_any_latch():
    """Review Focus 2: revoke F1 -> rearm -> run -> operator estop (gate latched, seen by on_tick) -> release ->
    rearm citing F1 -> REVOKE_REQUIRED; and the same after a health-lapse latch."""
    # gate latch (operator estop)
    a, f1 = armed()
    assert a.on_tick(NOW + 1, False, {"m-arm": NOW + 400}) == []  # running
    assert a.on_tick(NOW + 2, True, {}) == []  # operator estop: gate latched
    assert a.on_tick(NOW + 3, False, {}) == []  # operator release
    healthy(a, seq=2, now=NOW + 3)
    reply = a.rearm(rearm_params(attempt("a-2", 2, 3, 1, NOW + 100), f1), NOW + 3, GATE_OK, system_ok(f1))
    check_error(reply, "REFUSED", "REVOKE_REQUIRED")
    assert a.latched and a.control_epoch == 2

    # health lapse latch
    a, f1 = armed()
    assert a.on_tick(a.health_until, False, {})[0][0] == "health"
    healthy(a, seq=2, now=a.health_until)
    now = a.health_until - 1
    reply = a.rearm(rearm_params(attempt("a-2", 2, 3, 1, now + 100), f1), now, GATE_OK, system_ok(f1))
    check_error(reply, "REFUSED", "REVOKE_REQUIRED")
    assert a.latched and a.control_epoch == 2


def test_rearm_step1_scope_is_backend_identity():
    a = new_authority()  # every later step would refuse too: gate unknown, needs_revoke, no health ...
    params = rearm_params(attempt(binding=binding(robot_id="robot-2")), check_ack(
        new_authority().revoke(revoke_req(), NOW, Calls().stop, Calls().finalize_all), "revoke"))
    check_error(a.rearm(params, NOW + 500, None, SYSTEM_PENDING), "BACKEND_IDENTITY")
    params = rearm_params(attempt(simulated=False), params["fence"])
    check_error(a.rearm(params, NOW + 500, None, SYSTEM_PENDING), "BACKEND_IDENTITY")
    # a scope refusal is not recorded: the attempt id is still free
    check_error(a.rearm(rearm_params(attempt(), params["fence"]), NOW + 500, None, SYSTEM_PENDING), "GATE_UNKNOWN")


def test_rearm_step2_attempt_replay_conflict():
    a = new_authority()
    fence = do_revoke(new_authority())
    check_error(a.rearm(rearm_params(attempt("a-1"), fence), NOW, GATE_OK, system_ok(fence)), "REFUSED",
                "REVOKE_REQUIRED")
    reply = a.rearm(rearm_params(attempt("a-1", reason="other"), fence), NOW + 500, None, SYSTEM_PENDING)
    check_error(reply, "REFUSED", "OPERATION_CONFLICT")


@pytest.mark.parametrize("gate,code", [(None, "GATE_UNKNOWN"), ({"latched": None}, "GATE_UNKNOWN"),
                                       (GATE_LATCHED, "ESTOP_ACTIVE")])
def test_rearm_step3_arm_api_gate(gate, code):
    a, f1 = armed()  # not latched (step 4), epoch 2 (step 5)
    params = rearm_params(attempt("a-2", 1, 5, 9, NOW), f1)
    check_error(a.rearm(params, NOW + 500, gate, SYSTEM_PENDING), code)


def test_rearm_step3_latched_gate_is_a_latch_observation():
    a, f1 = armed()
    check_error(a.rearm(rearm_params(attempt("a-2", 2, 3), f1), NOW, GATE_LATCHED, system_ok(f1)), "ESTOP_ACTIVE")
    assert a.latched and a.needs_revoke


def test_rearm_step4_not_latched():
    a, f1 = armed()  # epoch 2; the attempt also fails steps 5, 7, 8, 9, 10 and 11
    fence = copy.deepcopy(f1)
    fence["ack_at_ns"] = u64_str(NOW + 1)
    params = rearm_params(attempt("a-2", 1, 5, 9, NOW), fence)
    check_error(a.rearm(params, NOW + 10 * HEALTH_TTL, GATE_OK, SYSTEM_PENDING), "REFUSED", "NOT_LATCHED")
    assert not a.latched and a.control_epoch == 2


def test_rearm_step5_expected_epoch_is_backend_identity():
    a = new_authority()  # needs_revoke, no health; the attempt also fails 7, 8, 9 and 11
    fence = do_revoke(new_authority(), rev=4)
    params = rearm_params(attempt("a-1", 3, 4, 9, NOW), fence)
    check_error(a.rearm(params, NOW, GATE_OK, SYSTEM_PENDING), "BACKEND_IDENTITY")


def test_rearm_step6_revoke_required():
    a = new_authority()  # no revoke yet; the attempt also fails 7, 8, 9, 10 and 11
    fence = do_revoke(new_authority(), rev=4)
    params = rearm_params(attempt("a-1", 1, 2, 9, NOW), fence)
    check_error(a.rearm(params, NOW, GATE_OK, SYSTEM_PENDING), "REFUSED", "REVOKE_REQUIRED")


def test_rearm_step7_fence_not_byte_equal_to_the_latest_revoke():
    a = new_authority()
    f1 = do_revoke(a, "rv-1", rev=1)
    f2 = do_revoke(a, "rv-2", rev=2, now=NOW + 5)
    altered = copy.deepcopy(f2)
    altered["ack_at_ns"] = u64_str(NOW + 6)
    # the attempt names the latest stop_revision (step 8 would pass) and fails 9, 10 and 11
    for fence, requested in ((f1, "rv-1"), (altered, "rv-2")):
        params = rearm_params(attempt(f"a-{requested}", 1, 2, 2, NOW), fence)
        reply = check_error(a.rearm(params, NOW, GATE_OK, SYSTEM_PENDING), "FENCE_SUPERSEDED")
        assert reply["superseded"] == superseded(requested, "rv-2", 2)
    assert a.latched and a.control_epoch == 1


def test_rearm_step8_stop_revision_differs():
    a = new_authority()
    f1 = do_revoke(a, "rv-1", rev=3)
    params = rearm_params(attempt("a-1", 1, 2, 2, NOW), f1)  # also fails 9, 10 and 11
    reply = check_error(a.rearm(params, NOW, GATE_OK, SYSTEM_PENDING), "FENCE_SUPERSEDED")
    assert reply["superseded"] == superseded("rv-1", "rv-1", 1)


def test_rearm_step9_deadline():
    a = new_authority()
    f1 = do_revoke(a)
    params = rearm_params(attempt("a-1", 1, 2, 1, NOW), f1)  # now == D_adapter; also fails 10 and 11
    check_error(a.rearm(params, NOW, GATE_OK, SYSTEM_PENDING), "REFUSED", "DEADLINE")
    params = rearm_params(attempt("a-2", 1, 2, 1, NOW + 1), f1)  # one ns before the deadline: step 10 decides
    check_error(a.rearm(params, NOW, GATE_OK, SYSTEM_PENDING), "REFUSED", "HEALTH")


def test_rearm_step10_no_current_health():
    a = new_authority()
    f1 = do_revoke(a)
    check_error(a.rearm(rearm_params(attempt("a-1"), f1), NOW, GATE_OK, SYSTEM_PENDING), "REFUSED", "HEALTH")
    healthy(a, now=NOW)
    later = a.health_until  # the pulse has expired
    params = rearm_params(attempt("a-2", d_adapter=later + 100), f1)
    check_error(a.rearm(params, later, GATE_OK, SYSTEM_PENDING), "REFUSED", "HEALTH")


@pytest.mark.parametrize("system,code,detail", [
    (SYSTEM_PENDING, "STOP_PENDING", None),
    (Verdict("unconfirmed", "MOTION_ACTIVE", None), "BACKEND_UNCONFIRMED", "MOTION_ACTIVE"),
    (Verdict("unconfirmed", "STOP_BEFORE_FENCE", None), "BACKEND_UNCONFIRMED", "STOP_BEFORE_FENCE"),
    (Verdict("unconfirmed", "NO_FENCE_STOP", None), "BACKEND_UNCONFIRMED", "NO_FENCE_STOP"),
    (Verdict("unconfirmed", None, None), "STOP_PENDING", None),  # no schema detail: still never positive
    (Verdict("other", None, {}), "STOP_PENDING", None),
])
def test_rearm_step11_system_role_not_positive(system, code, detail):
    a = new_authority()
    f1 = do_revoke(a)
    healthy(a)
    check_error(a.rearm(rearm_params(attempt(), f1), NOW, GATE_OK, system), code, detail)
    assert a.latched and a.control_epoch == 1


def test_rearm_step11_positive_role_of_another_stop_is_pending():
    a = new_authority()
    f1 = do_revoke(a, "rv-1")
    f2 = do_revoke(a, "rv-2")
    healthy(a)
    check_error(a.rearm(rearm_params(attempt("a-1"), f2), NOW, GATE_OK, system_ok(f1)), "STOP_PENDING")
    check_error(a.rearm(rearm_params(attempt("a-2"), f2), NOW, GATE_OK, Verdict("ok", None, None)), "STOP_PENDING")
    assert a.latched and a.control_epoch == 1
    check_rearmed(a.rearm(rearm_params(attempt("a-3"), f2), NOW, GATE_OK, system_ok(f2)))


def test_rearm_unconfirmed_details_are_the_schema_enum():
    alts = SCHEMA.defs["ArmError"]["one_of"]
    enum = next(alt["fields"]["detail"]["enum"] for alt in alts
                if alt["fields"]["code"]["enum"] == ["BACKEND_UNCONFIRMED"])
    assert set(UNCONFIRMED_DETAILS) == set(enum)


def test_rearm_success_sets_the_epoch_and_unlatches():
    a = new_authority()
    f1 = do_revoke(a, rev=4)
    healthy(a)
    reply = check_rearmed(a.rearm(rearm_params(attempt("a-1", 1, 7, 4), f1), NOW + 3, GATE_OK, system_ok(f1)))
    assert reply == {"attempt_id": "a-1", "control_epoch": "7", "armed_at_ns": u64_str(NOW + 3)}
    assert (a.control_epoch, a.latched, a.needs_revoke) == (7, False, False)


def test_rearm_attempt_replay_returns_the_recorded_result():
    a, f1 = armed()
    first = a.rearm(rearm_params(attempt("a-1", 1, 2, 1, NOW + 100), f1), NOW + 50, GATE_OK, system_ok(f1))
    assert check_rearmed(first)["armed_at_ns"] == u64_str(NOW)  # the original answer, not a second arming
    a.on_tick(NOW + 60, True, {})  # latched again; a replay changes nothing
    again = a.rearm(rearm_params(attempt("a-1", 1, 2, 1, NOW + 100), f1), NOW + 61, None, SYSTEM_PENDING)
    assert again == first
    assert a.latched and a.needs_revoke and a.control_epoch == 2


def test_rearm_refused_attempt_is_final():
    a = new_authority()
    f1 = do_revoke(a)
    healthy(a)
    params = rearm_params(attempt("a-1"), f1)
    check_error(a.rearm(params, NOW, GATE_OK, SYSTEM_PENDING), "STOP_PENDING")
    check_error(a.rearm(copy.deepcopy(params), NOW + 1, GATE_OK, system_ok(f1)), "STOP_PENDING")
    assert a.latched
    check_rearmed(a.rearm(rearm_params(attempt("a-2"), f1), NOW + 1, GATE_OK, system_ok(f1)))
    assert not a.latched


# =============================================================================
# max_pending: kept operation records
# =============================================================================


def test_max_pending_evicts_the_oldest_retire_and_keeps_latest_revoke_and_rearm():
    a, f1 = armed(new_authority(max_pending=3))  # records: rv-1 (fence 1), a-1
    m = Motion("m-arm", "task-1", "arm", False)
    check_ack(a.retire(retire_req("rt-1"), NOW, m, Calls().stop), "retire")  # fence 2
    check_ack(a.retire(retire_req("rt-2"), NOW, m, Calls().stop), "retire")  # fence 3: evicts fence 2
    assert a.fence(2) is None and a.fence(3) is not None
    assert a.fence(1) is not None and a.latest_revoke().ack == f1
    replay = a.rearm(rearm_params(attempt("a-1", 1, 2, 1, NOW + 100), f1), NOW, GATE_OK, system_ok(f1))
    assert check_rearmed(replay)["control_epoch"] == "2"  # the latest rearm attempt is still recorded
    # an evicted operation is forgotten: its id runs again as a new retire
    ack = check_ack(a.retire(retire_req("rt-1"), NOW, m, Calls().stop), "retire")
    assert ack["fence_seq"] == "4" and a.fence(3) is None


def test_max_pending_evicts_the_oldest_unprotected_record_an_older_revoke_before_a_newer_retire():
    a = new_authority(max_pending=4)
    do_revoke(a, "rv-1", rev=1)
    healthy(a)
    f2 = do_revoke(a, "rv-2", rev=1)
    check_rearmed(a.rearm(rearm_params(attempt("a-1"), f2), NOW, GATE_OK, system_ok(f2)))  # rv-1, rv-2, a-1
    m = Motion("m-arm", "task-1", "arm", False)
    check_ack(a.retire(retire_req("rt-1"), NOW, m, Calls().stop), "retire")  # fence 3: 4 records, none goes
    check_ack(a.retire(retire_req("rt-2"), NOW, m, Calls().stop), "retire")  # fence 4: rv-1 goes (oldest)
    assert a.fence(1) is None and a.fence(3) is not None and a.fence(4) is not None
    check_ack(a.retire(retire_req("rt-3"), NOW, m, Calls().stop), "retire")  # fence 5: rt-1 goes
    assert a.fence(3) is None and a.fence(4) is not None and a.fence(5) is not None
    do_revoke(a, "rv-3", rev=1, epoch=2)  # fence 6: rv-2 is no longer the latest revoke, and the oldest: it goes
    assert a.fence(2) is None and a.fence(4) is not None and a.fence(5) is not None
    check_error(a.retire(retire_req("rt-4"), NOW, m, Calls().stop), "FENCE_SUPERSEDED")  # latched: not recorded
    assert [a.fence(n) is not None for n in range(1, 7)] == [False, False, False, True, True, True]


@pytest.mark.parametrize("max_pending", [3, 16])
def test_max_pending_keeps_the_latest_retire_through_many_motion_cycles(max_pending):
    """A gateway settles each executed motion with retire -> revoke -> a replay of that retire -> rearm (found in a
    gateway's fake-arm end-to-end run). With retires evicted first, the older revokes and rearm attempts filled every
    record (after 8 cycles at max_pending 16, at once at 3); from then on each new retire was evicted as soon as its
    revoke landed, and the replay of the retire was answered FENCE_SUPERSEDED (the domain is latched) instead of its
    acknowledgement."""
    a, _ = armed(new_authority(max_pending=max_pending))
    for k in range(1, 21):
        epoch, rev = a.control_epoch, k + 1
        m = Motion(f"m-{k}", f"task-{k}", "arm", False)  # the motion had already ended: NO_FENCE_STOP
        req = retire_req(f"rt-{k}", task=f"task-{k}", motion=f"m-{k}", epoch=epoch)
        ack = check_ack(a.retire(copy.deepcopy(req), NOW, m, Calls().stop), "retire")
        f = do_revoke(a, f"rv-{k + 1}", rev=rev, epoch=epoch)
        assert a.retire(copy.deepcopy(req), NOW, m, Calls().stop) == ack, f"cycle {k}: the retire was evicted"
        healthy(a, seq=k + 1)
        att = attempt(f"a-{k + 1}", epoch, epoch + 1, rev, NOW + 100)
        check_rearmed(a.rearm(rearm_params(att, f), NOW, GATE_OK, system_ok(f)))
        assert len(a._records) <= max_pending


def test_max_pending_evicts_an_older_retire_before_a_newer_revoke():
    """Kind does not order eviction in either direction: an older retire goes before a newer, no longer latest,
    revoke."""
    a, _ = armed(new_authority(max_pending=3))  # rv-1 (fence 1), a-1
    m = Motion("m-arm", "task-1", "arm", False)
    check_ack(a.retire(retire_req("rt-1"), NOW, m, Calls().stop), "retire")  # fence 2: 3 records
    do_revoke(a, "rv-2", rev=1, epoch=2)  # fence 3: rv-1 goes (oldest)
    do_revoke(a, "rv-3", rev=1, epoch=2)  # fence 4: rt-1 goes (older than rv-2), not rv-2
    assert [a.fence(n) is not None for n in range(1, 5)] == [False, False, True, True]


def test_max_pending_never_evicts_the_retire_just_recorded():
    a = new_authority(max_pending=3)
    do_revoke(a, "rv-1", rev=1)
    healthy(a)
    f2 = do_revoke(a, "rv-2", rev=1)
    check_rearmed(a.rearm(rearm_params(attempt("a-1"), f2), NOW, GATE_OK, system_ok(f2)))  # rv-1, rv-2, a-1
    ack = check_ack(a.retire(retire_req("rt-1"), NOW, Motion("m-arm", "task-1", "arm", False), Calls().stop),
                    "retire")
    assert a.fence(3).ack == ack and a.fence(1) is None  # the older revoke goes, the new retire stays


def test_max_pending_evicts_older_rearm_attempts():
    a = new_authority(max_pending=2)
    f1 = do_revoke(a)
    check_error(a.rearm(rearm_params(attempt("a-1"), f1), NOW, GATE_OK, system_ok(f1)), "REFUSED", "HEALTH")
    check_error(a.rearm(rearm_params(attempt("a-2"), f1), NOW, GATE_OK, system_ok(f1)), "REFUSED", "HEALTH")
    healthy(a)
    # a-1 was evicted (rv-1 and a-2 are the latest): it is evaluated afresh
    check_rearmed(a.rearm(rearm_params(attempt("a-1"), f1), NOW, GATE_OK, system_ok(f1)))


def test_max_pending_retire_that_needs_the_latest_revoke_or_rearm_evicted_is_capacity():
    a, _ = armed(new_authority(max_pending=2))  # rv-1 and a-1 are both kept for good
    calls = Calls()
    reply = a.retire(retire_req(), NOW, Motion("m-arm", "task-1", "arm", True), calls.stop)
    check_error(reply, "REFUSED", "CAPACITY")
    assert calls.log == [] and a.fence_seq == 1 and a.fence(2) is None


def test_revoke_is_never_refused_for_capacity():
    a, _ = armed(new_authority(max_pending=1))  # rv-1 and a-1 kept above the bound
    calls = Calls()
    ack = check_ack(a.revoke(revoke_req("rv-2", rev=1, epoch=2), NOW, calls.stop, calls.finalize_all), "revoke")
    assert calls.log[0] == ("stop", f"arm-exec:f2:{INST8}")
    assert a.latest_revoke().ack == ack and a.fence(1) is None  # rv-1 is no longer the latest: evicted


# =============================================================================
# purity (Ruling B4)
# =============================================================================


def test_authority_reads_no_clock_and_does_no_io():
    tree = ast.parse(open(authority_module.__file__, encoding="utf-8").read())
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module or "")
    assert modules <= {"copy", "typing", "dora_moveit.arm_exec.codec", "dora_moveit.arm_exec.config",
                       "dora_moveit.arm_exec.samples"}, modules
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not names & {"open", "print", "input", "time", "socket", "os"}
