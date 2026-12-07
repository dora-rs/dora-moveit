"""Sample store: arrival, stop evidence windows, gripper sample, stream state (synthetic stamped messages)."""

import pytest

from dora_moveit.arm_exec import SCHEMA_PATH
from dora_moveit.arm_exec.codec import load_schema
from dora_moveit.arm_exec.samples import SampleStore, Verdict
from dora_moveit.controller.messages import (Ack, ArmStatus, ChainState, EndEffectorState, JointState,
                                             SourceStamp)

BOOT = "boot-a"
NAMES = ("j1", "j2")
SCHEMA = load_schema(SCHEMA_PATH)


def new_store(history_ns=1_000_000):
    return SampleStore(BOOT, NAMES, history_ns)


def stamp(seq, ns, inst="inst-1", boot=BOOT, unc=0):
    return SourceStamp(seq, ns, inst, boot, unc)


def js(seq, ns, pos=(0.0, 0.0), inst="inst-1", boot=BOOT, unc=0, source=True):
    src = stamp(seq, ns, inst, boot, unc) if source else None
    return JointState(1.0, {"arm": ChainState(NAMES, tuple(pos), None)}, src)


def ee(state="idle", fault=None, id=None, position=0.5):
    return EndEffectorState("gripper", position, None, id, state, fault)


def st(seq, ns, stop=None, end_effector=None, inst="inst-1", boot=BOOT, unc=0, source=True):
    src = stamp(seq, ns, inst, boot, unc) if source else None
    return ArmStatus(1.0, "1.2", "idle", None, True, None, stop, None, None, None, end_effector, src)


def feed_joints(store, first_seq, stamps, **kw):
    for i, ns in enumerate(stamps):
        store.on_joint_state(js(first_seq + i, ns, **kw))


def confirmed_store(changed=100, unc=0):
    s = new_store()
    s.on_status(st(1, 90, Ack("stop-1", "issued", 90)))
    s.on_status(st(2, 105, Ack("stop-1", "confirmed", changed), unc=unc))
    return s


# ---- joint window -------------------------------------------------------

def test_positive_window_computes_range_gaps_samples():
    s = new_store()
    s.on_joint_state(js(1, 100, (0.10, 1.00)))
    s.on_joint_state(js(2, 110, (0.12, 0.98)))
    s.on_joint_state(js(3, 130, (0.11, 1.01)))
    v = s.joint_role(100, "inst-1", 30)
    assert v.kind == "ok" and v.detail is None
    r = v.value
    assert (r["first_seq"], r["last_seq"], r["samples"], r["max_gap_ns"]) == ("1", "3", "3", "20")
    assert r["window_start"] == {"value_ns": "100", "uncertainty_ns": "0", "clock_domain": BOOT}
    assert r["window_end"]["value_ns"] == "130"
    assert r["joint_position_range_rad"]["j1"] == pytest.approx(0.02)
    assert r["joint_position_range_rad"]["j2"] == pytest.approx(0.03)
    SCHEMA.validate("JointRole", r)


def test_window_too_short_is_pending():
    s = new_store()
    feed_joints(s, 1, [100, 110])
    assert s.joint_role(100, "inst-1", 50) == Verdict("pending", "STOP_PENDING", None)


def test_single_sample_is_pending():
    s = new_store()
    feed_joints(s, 1, [100])
    assert s.joint_role(100, "inst-1", 0).kind == "pending"
    assert new_store().joint_role(100, "inst-1", 0).kind == "pending"


def test_window_starts_at_confirmation_not_ack():
    s = new_store()
    feed_joints(s, 1, [100, 110, 120, 130, 140], pos=(0.0, 0.0))
    # the caller passes the later of ack and confirmation; here the confirmation (120)
    v = s.joint_role(120, "inst-1", 20)
    assert v.kind == "ok"
    assert (v.value["first_seq"], v.value["samples"]) == ("3", "3")
    assert v.value["window_start"]["value_ns"] == "120"


def test_gap_in_window_is_seq_gap():
    s = new_store()
    s.on_joint_state(js(1, 100))
    s.on_joint_state(js(2, 110))
    s.on_joint_state(js(4, 130))
    assert s.joint_role(100, "inst-1", 10) == Verdict("unconfirmed", "SEQ_GAP", None)


def test_gap_before_the_window_does_not_matter():
    s = new_store()
    s.on_joint_state(js(1, 80))
    s.on_joint_state(js(5, 100))
    s.on_joint_state(js(6, 110))
    assert s.joint_role(100, "inst-1", 10).kind == "ok"


def test_repeat_in_window_is_seq_gap():
    s = new_store()
    s.on_joint_state(js(1, 100))
    s.on_joint_state(js(2, 110))
    s.on_joint_state(js(2, 112))
    s.on_joint_state(js(3, 120))
    assert s.joint_role(100, "inst-1", 10).detail == "SEQ_GAP"


def test_stamp_backwards_in_window():
    s = new_store()
    s.on_joint_state(js(1, 100))
    s.on_joint_state(js(2, 120))
    s.on_joint_state(js(3, 110))
    assert s.joint_role(100, "inst-1", 5).detail == "STAMP_BACKWARDS"


def test_new_instance_in_window_is_unconfirmed_even_when_long_and_restart_latches():
    s = new_store()
    feed_joints(s, 1, [100, 110, 120, 130])
    assert s.joint_role(100, "inst-1", 20).kind == "ok"
    assert s.restart_required is False
    s.on_joint_state(js(1, 140, inst="inst-2"))
    v = s.joint_role(100, "inst-1", 20)
    assert v == Verdict("unconfirmed", "NEW_INSTANCE", None)  # never a short positive
    assert s.restart_required is True
    s.on_joint_state(js(2, 150, inst="inst-2"))  # the stream is clean again; the latch stays
    assert s.restart_required is True
    assert s.joint_role(100, "inst-1", 20).detail == "NEW_INSTANCE"


def test_only_foreign_instance_samples_is_new_instance():
    s = new_store()
    s.on_joint_state(js(1, 100, inst="inst-2"))
    assert s.joint_role(100, "inst-1", 0).detail == "NEW_INSTANCE"


def test_window_uses_only_the_system_instance():
    s = new_store()
    feed_joints(s, 1, [100, 110, 120], inst="inst-1")
    feed_joints(s, 1, [130, 140], inst="inst-2")
    assert s.joint_role(125, "inst-2", 10).kind == "ok"  # window of inst-2 alone
    assert s.joint_role(125, "inst-2", 10).value["first_seq"] == "1"
    assert s.joint_role(100, "inst-2", 10).detail == "NEW_INSTANCE"  # inst-1 stamps inside the time window
    assert s.joint_role(100, "inst-1", 10).detail == "NEW_INSTANCE"


def test_other_boot_in_window():
    s = new_store()
    s.on_joint_state(js(1, 100))
    s.on_joint_state(js(2, 110))
    s.on_joint_state(js(3, 120, boot="boot-b"))
    assert s.joint_role(100, "inst-1", 10).detail == "BOOT_MISMATCH"


def test_unstamped_after_confirmation():
    s = new_store()
    s.on_joint_state(js(1, 100))
    s.on_joint_state(js(2, 110))
    s.on_joint_state(js(0, 0, source=False))
    s.on_joint_state(js(3, 120))
    assert s.joint_role(100, "inst-1", 10).detail == "UNSTAMPED"


def test_unstamped_before_the_first_window_sample():
    s = new_store()
    s.on_joint_state(js(1, 90))
    s.on_joint_state(js(0, 0, source=False))
    s.on_joint_state(js(3, 110))
    s.on_joint_state(js(4, 120))
    assert s.joint_role(100, "inst-1", 10).detail == "UNSTAMPED"


def test_unstamped_before_the_confirmation_is_ignored():
    s = new_store()
    s.on_joint_state(js(0, 0, source=False))
    s.on_joint_state(js(1, 90))
    s.on_joint_state(js(2, 100))
    s.on_joint_state(js(3, 110))
    assert s.joint_role(100, "inst-1", 10).kind == "ok"


def test_uncertainty_carried_end_to_end():
    s = confirmed_store(changed=100, unc=7)
    s.on_joint_state(js(1, 100, unc=3))
    s.on_joint_state(js(2, 130, unc=4))
    jr = s.joint_role(100, "inst-1", 10).value
    assert jr["window_start"]["uncertainty_ns"] == "3" and jr["window_end"]["uncertainty_ns"] == "4"
    sr = s.system_role("stop-1", 50, False).value
    assert sr["stop_changed_at"]["uncertainty_ns"] == "7" and sr["sampled_at"]["uncertainty_ns"] == "7"
    SCHEMA.validate("JointRole", jr)
    SCHEMA.validate("SystemRole", sr)
    m = s.arrival({"j1": 0.0, "j2": 0.0}, 0.01, 100)
    assert m["sampled_at"]["uncertainty_ns"] == "4"


def test_backwards_stamp_is_not_swallowed_by_the_anchor():
    s = new_store()
    for seq, ns in [(1, 100), (2, 120), (3, 90), (4, 130), (5, 140), (6, 150), (7, 160)]:
        s.on_joint_state(js(seq, ns))
    assert s.joint_role(105, "inst-1", 10) == Verdict("unconfirmed", "STAMP_BACKWARDS", None)


def test_early_foreign_instance_inside_the_time_window():
    s = new_store()
    s.on_joint_state(js(1, 100, inst="inst-1"))
    s.on_joint_state(js(1, 110, inst="inst-2"))
    s.on_joint_state(js(2, 115, inst="inst-2"))
    feed_joints(s, 2, [120, 130, 140, 150], inst="inst-1")
    assert s.joint_role(105, "inst-1", 10) == Verdict("unconfirmed", "NEW_INSTANCE", None)
    assert s.restart_required is True


def test_missing_joint_in_window_is_joints_missing():
    s = new_store()
    for seq, ns in [(1, 100), (2, 110), (3, 120)]:
        s.on_joint_state(JointState(1.0, {"arm": ChainState(("j1",), (0.0,), None)}, stamp(seq, ns)))
    assert s.joint_role(100, "inst-1", 10) == Verdict("unconfirmed", "JOINTS_MISSING", None)
    s2 = new_store()
    s2.on_joint_state(js(1, 100))
    s2.on_joint_state(JointState(1.0, {"arm": ChainState(("j1",), (0.0,), None)}, stamp(2, 110)))
    assert s2.joint_role(100, "inst-1", 10).detail == "JOINTS_MISSING"  # one sample is enough


# ---- system role --------------------------------------------------------

def test_system_role_ok_validates():
    s = confirmed_store(changed=100)
    v = s.system_role("stop-1", 100, False)
    assert v.kind == "ok"
    assert v.value["stop_changed_at"] == {"value_ns": "100", "uncertainty_ns": "0", "clock_domain": BOOT}
    assert (v.value["seq"], v.value["source_instance"], v.value["stop_state"]) == ("2", "inst-1", "confirmed")
    SCHEMA.validate("SystemRole", v.value)


def test_system_role_no_stop_id():
    assert new_store().system_role(None, 0, False) == Verdict("unconfirmed", "NO_FENCE_STOP", None)


def test_system_role_issued_or_unknown_is_pending():
    s = new_store()
    assert s.system_role("stop-1", 0, False).kind == "pending"
    s.on_status(st(1, 90, Ack("stop-1", "issued", 90)))
    assert s.system_role("stop-1", 0, False) == Verdict("pending", "STOP_PENDING", None)


def test_system_role_failed():
    s = new_store()
    s.on_status(st(1, 90, Ack("stop-1", "failed", 90)))
    assert s.system_role("stop-1", 0, False).detail == "STOP_FAILED"


def test_system_role_confirmed_before_fence():
    s = confirmed_store(changed=100)
    assert s.system_role("stop-1", 101, False) == Verdict("unconfirmed", "STOP_BEFORE_FENCE", None)


def test_system_role_motion_active():
    s = confirmed_store(changed=100)
    assert s.system_role("stop-1", 100, True).detail == "MOTION_ACTIVE"


def test_system_role_last_report_per_stop_id_decides():
    s = confirmed_store(changed=100)
    s.on_status(st(3, 120, Ack("stop-1", "failed", 120)))
    assert s.system_role("stop-1", 0, False).detail == "STOP_FAILED"


def test_system_role_unstamped_status_is_not_a_report():
    s = new_store()
    s.on_status(st(0, 0, Ack("stop-1", "confirmed", 100), source=False))
    assert s.system_role("stop-1", 0, False).kind == "pending"


# ---- gripper role -------------------------------------------------------

def gripper_store(state, fault=None, with_ee=True):
    s = new_store()
    s.on_status(st(1, 100, end_effector=ee(state, fault) if with_ee else None))
    return s


def test_gripper_moving_is_pending():
    assert gripper_store("moving").gripper_role(100) == Verdict("pending", "STOP_PENDING", None)


@pytest.mark.parametrize("state,fault", [("idle", None), ("reached", None), ("blocked", None),
                                         ("failed", "stopped"), ("failed", "estop")])
def test_gripper_positive(state, fault):
    v = gripper_store(state, fault).gripper_role(100)
    assert v.kind == "ok"
    assert (v.value["state"], v.value["fault"]) == (state, fault)
    SCHEMA.validate("GripperRole", v.value)


def test_gripper_other_fault():
    assert gripper_store("failed", "overtemp").gripper_role(100) == Verdict("unconfirmed", "GRIPPER_FAULT", None)


def test_gripper_no_end_effector():
    assert gripper_store("idle", with_ee=False).gripper_role(100).detail == "NO_GRIPPER_STATE"


def test_gripper_newest_at_or_after_confirmation():
    s = new_store()
    s.on_status(st(1, 90, end_effector=ee("failed", "overtemp")))
    assert s.gripper_role(100).kind == "pending"  # nothing at or after 100 yet
    s.on_status(st(2, 100, end_effector=ee("moving")))
    s.on_status(st(3, 110, end_effector=ee("idle")))
    assert s.gripper_role(100).kind == "ok"
    s.on_status(st(4, 120, end_effector=ee("moving")))
    assert s.gripper_role(100).kind == "pending"


# ---- arrival and gripper sample ----------------------------------------

def test_arrival_newest_in_tolerance_after_since():
    s = new_store()
    s.on_joint_state(js(1, 100, (1.0, 2.0)))
    s.on_joint_state(js(2, 110, (1.005, 2.0)))
    s.on_joint_state(js(3, 120, (1.01, 2.0)))
    s.on_joint_state(js(4, 130, (1.5, 2.0)))  # out of tolerance, newest
    m = s.arrival({"j1": 1.0, "j2": 2.0}, 0.02, 105)
    assert m["seq"] == "3" and m["sampled_at"]["value_ns"] == "120"
    assert m["positions"] == {"j1": 1.01, "j2": 2.0} and m["tolerance_rad"] == 0.02
    assert m["source_id"] == "arm_joint_state"
    SCHEMA.validate("Measured", m)


def test_arrival_none_when_out_of_tolerance_or_before_since():
    s = new_store()
    s.on_joint_state(js(1, 100, (1.0, 2.0)))
    s.on_joint_state(js(2, 110, (1.5, 2.0)))
    assert s.arrival({"j1": 1.0, "j2": 2.0}, 0.02, 105) is None
    assert s.arrival({"j1": 1.0, "j2": 2.0}, 0.02, 101) is None


def test_arrival_positions_keys_equal_final_joints():
    s = new_store()
    s.on_joint_state(js(1, 100, (1.0, 2.0)))
    m = s.arrival({"j2": 2.0}, 0.02, 100)
    assert set(m["positions"]) == {"j2"}


def test_arrival_requires_current_instance():
    s = new_store()
    s.on_joint_state(js(1, 100, (1.0, 2.0), inst="inst-1"))
    s.on_joint_state(js(1, 110, (5.0, 5.0), inst="inst-2"))
    assert s.arrival({"j1": 1.0, "j2": 2.0}, 0.02, 100) is None


def test_gripper_sample_first_matching_status():
    s = new_store()
    s.on_status(st(1, 100, end_effector=ee("moving", id="g1")))
    s.on_status(st(2, 110, end_effector=ee("reached", id="g0", position=0.1)))
    s.on_status(st(3, 120, end_effector=ee("reached", id="g1", position=0.4)))
    s.on_status(st(4, 130, end_effector=ee("reached", id="g1", position=0.9)))
    m = s.gripper_sample("g1", "reached", 100)
    assert m["outcome"] == "reached" and m["position"] == 0.4 and m["seq"] == "3"
    SCHEMA.validate("GripperMeasured", m)
    assert s.gripper_sample("g1", "blocked", 100) is None
    assert s.gripper_sample("g1", "reached", 125)["seq"] == "4"


# ---- stream state, eviction ---------------------------------------------

def test_stream_state_ready_and_faults():
    s = new_store()
    s.on_joint_state(js(1, 100))
    s.on_status(st(1, 100))
    assert s.stream_state() is None
    s.on_joint_state(js(0, 0, source=False))
    assert s.stream_state() == "UNSTAMPED"
    s.on_joint_state(js(2, 110))
    assert s.stream_state() is None
    s.on_joint_state(js(3, 120, boot="boot-b"))
    assert s.stream_state() == "BOOT_MISMATCH"


def test_empty_port_is_unstamped_not_ready():
    s = new_store()
    assert s.stream_state() == "UNSTAMPED"
    s.on_joint_state(js(1, 100))
    assert s.stream_state() == "UNSTAMPED"  # only joint messages so far
    s.on_status(st(1, 100))
    assert s.stream_state() is None
    s2 = new_store()
    s2.on_status(st(0, 0, source=False))
    s2.on_joint_state(js(1, 100))
    assert s2.stream_state() == "UNSTAMPED"  # an unstamped status is not a stamped stream


def test_boot_mismatch_latches_restart_required():
    s = new_store()
    feed_joints(s, 1, [100, 110])
    assert s.restart_required is False
    s.on_joint_state(js(3, 120, boot="boot-b"))
    assert s.stream_state() == "BOOT_MISMATCH"
    assert s.restart_required is True
    s.on_joint_state(js(3, 130))  # clean message of the original instance
    s.on_joint_state(js(4, 140))
    assert s.restart_required is True


def test_stream_state_cross_port_instance_mismatch():
    s = new_store()
    s.on_joint_state(js(1, 100, inst="inst-1"))
    s.on_status(st(1, 100, inst="inst-2"))
    assert s.stream_state() == "NEW_INSTANCE"
    assert s.restart_required is True
    s.on_status(st(1, 110, inst="inst-1"))  # tracker new_instance verdict on this very message
    assert s.stream_state() == "NEW_INSTANCE"
    s.on_status(st(2, 120, inst="inst-1"))
    assert s.stream_state() is None
    assert s.restart_required is True


def test_history_eviction():
    s = new_store(history_ns=50)
    feed_joints(s, 1, [100, 110, 120, 200])
    assert [e.source.seq for e in s._joints] == [4]
    assert s.joint_role(100, "inst-1", 0).kind == "pending"
    s2 = new_store(history_ns=50)
    s2.on_status(st(1, 100, Ack("stop-1", "confirmed", 100)))
    s2.on_status(st(2, 200))
    assert s2.system_role("stop-1", 0, False).kind == "pending"  # the old report was evicted


def test_pinned_stop_report_outlives_the_history_until_a_newer_pin():
    """Ruling B22 (I1): the latest revoke's stop report is never evicted; the adapter keeps re-sending the
    confirmed stop with its old ``stamp_mono_ns``, and without the pin each copy was deleted in the same call."""
    s = new_store(history_ns=50)
    s.pin_stop("stop-1")
    s.on_status(st(1, 100, Ack("stop-0", "confirmed", 100)))
    s.on_status(st(2, 101, Ack("stop-1", "confirmed", 100)))
    for seq, ns in ((3, 200), (4, 300), (5, 400)):
        s.on_status(st(seq, ns, Ack("stop-1", "confirmed", 100)))
    assert s.system_role("stop-1", 100, False).kind == "ok"
    assert s.system_role("stop-0", 100, False).kind == "pending"  # an unpinned old report still goes
    s.pin_stop("stop-2")  # a newer revoke: the old pin is released at the next status
    s.on_status(st(6, 500, Ack("stop-2", "issued", 500)))
    assert s.system_role("stop-1", 100, False).kind == "pending"
    assert s.system_role("stop-2", 500, False).kind == "pending"


@pytest.mark.parametrize("seq,ns,why", [(2, 106, "repeat"), (3, 104, "backwards"), (5, 120, "gap")])
def test_a_status_that_does_not_continue_the_stream_never_overwrites_a_stop_report(seq, ns, why):
    """Only a continuing status (tracker verdict None) records a stop report; the next continuing one decides."""
    s = confirmed_store(changed=100)  # seq 1 issued, seq 2 confirmed (stamp 105)
    s.on_status(st(seq, ns, Ack("stop-1", "failed", ns)))
    assert s.system_role("stop-1", 100, False).kind == "ok", why
    s.on_status(st(seq + 1, max(ns, 105) + 10, Ack("stop-1", "failed", max(ns, 105) + 10)))
    assert s.system_role("stop-1", 100, False).detail == "STOP_FAILED"
