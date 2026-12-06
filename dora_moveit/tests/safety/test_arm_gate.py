import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from dora_moveit.controller.messages import (
    Ack, ArmStatus, ChainTarget, EndEffectorCommand, EndEffectorState, EstopState, Setpoint, TrajPoint, Trajectory, chain_spec,
)
from dora_moveit.description.arm import parse_arm_description
from dora_moveit.safety.arm_gate import ArmGate

FIX = Path(__file__).parents[1] / "description" / "fixtures" / "ref_arm.arm.yaml"
ANY = object()


def _desc():
    return parse_arm_description(yaml.safe_load(FIX.read_text()))


def _build(mode):
    desc = _desc()
    spec = chain_spec(desc)
    lower = {c.name: np.array([j.lower for j in c.joints]) for c in desc.chains}
    upper = {c.name: np.array([j.upper for j in c.joints]) for c in desc.chains}
    return ArmGate(mode, spec, lower, upper), spec, lower, upper


@pytest.fixture
def parts():
    return _build("local")


@pytest.fixture
def gate(parts):
    return parts[0]


@pytest.fixture
def gate_external():
    return _build("external")[0]


def _names(gate):
    return gate.spec


def _sp(gate, offset=0.0, seq=1):
    chains = {c: ChainTarget(names, tuple(0.0 + offset for _ in names)) for c, names in gate.spec.items()}
    return Setpoint(seq, 0.1, chains)


def _traj(gate, value=0.0):
    return Trajectory("t1", "exact", 0.02, 2.0, dict(gate.spec),
                      (TrajPoint(0.0, {c: tuple(0.0 for _ in n) for c, n in gate.spec.items()}),
                       TrajPoint(1.0, {c: tuple(value for _ in n) for c, n in gate.spec.items()})))


def _status(estop=None, stop=None, release=None, fault=None):
    return ArmStatus(0.0, "1.0", "setpoint", None, True, estop, stop, release, None, fault)


def ports(out):
    return [p for p, _ in out]


def status_of(out):
    return [m for p, m in out if p == "gate_status"][-1]


def test_setpoints_pass_when_clear(gate):
    sp = _sp(gate)
    assert gate.on_setpoint(sp, 0.0) == [("joint_setpoint", sp)]
    tr = _traj(gate)
    assert gate.on_trajectory(tr, 0.1) == [("joint_trajectory", tr)]


def test_estop_request_latches_and_halts(gate):
    out = gate.on_estop_request("button", 0.0)
    assert ("estop", ANY) in [(p, ANY) for p, _ in out]
    assert dict(out)["estop"] == {"reason": "button"}
    assert dict(out)["halt"] == {"reason": "estop:button"}
    assert gate.on_setpoint(_sp(gate), 0.1) == [("halt", {"reason": "estop_latched"})]
    assert gate.latched


def test_setpoints_dropped_while_latched(gate):
    gate.on_estop_request("button", 0.0)
    assert gate.on_setpoint(_sp(gate), 0.1) == [("halt", {"reason": "estop_latched"})]
    for i in range(1, 3):
        assert gate.on_setpoint(_sp(gate), 0.1 + i * 0.02) == [("halt", {"reason": "estop_latched"})]
    assert gate.on_trajectory(_traj(gate), 0.2) == [("halt", {"reason": "estop_latched"})]
    out = gate.tick(0.3)
    st = status_of(out)
    assert st["dropped"] == 4 and st["last_drop"] == "estop_latched"
    assert st["latched"] and st["latch_reason"] == "button"


def test_release_does_not_resume_execution(gate):
    gate.on_estop_request("button", 0.0)
    gate.on_setpoint(_sp(gate), 0.1)
    gate.on_release_request("r1", 0.2)
    out = gate.on_arm_status(_status(release=Ack("r1", "done")), 0.3)
    assert not gate.latched
    assert ports(out) == ["gate_status"]  # nothing replayed, no halt, no setpoint
    assert gate.on_setpoint(_sp(gate), 0.4) == [("joint_setpoint", _sp(gate))]


def test_local_release_forwards_and_unlatches_on_adapter_confirm(gate):
    gate.on_estop_request("button", 0.0)
    out = gate.on_release_request("r1", 0.1)
    assert dict(out)["release"] == {"id": "r1"}
    # adapter still reports the estop: stay latched
    gate.on_arm_status(_status(estop=EstopState("button", "confirmed")), 0.2)
    assert gate.latched
    # estop cleared but release not yet done: stay latched
    gate.on_arm_status(_status(), 0.25)
    assert gate.latched
    # release done for another id: stay latched
    gate.on_arm_status(_status(release=Ack("other", "done")), 0.27)
    assert gate.latched
    out = gate.on_arm_status(_status(release=Ack("r1", "done")), 0.3)
    assert not gate.latched
    st = status_of(out)
    assert st["latched"] is False and st["latch_reason"] is None


def test_local_release_refused_stays_latched(gate):
    gate.on_estop_request("button", 0.0)
    gate.on_release_request("r1", 0.1)
    out = gate.on_arm_status(_status(release=Ack("r1", "refused")), 0.2)
    assert gate.latched and status_of(out)["last_drop"] == "release_refused"


def test_adapter_estop_clearing_alone_does_not_unlatch_local(gate):
    gate.on_estop_request("button", 0.0)
    gate.on_arm_status(_status(estop=EstopState("button", "issued")), 0.1)
    gate.on_arm_status(_status(), 0.2)
    assert gate.latched


def test_external_mode_does_not_forward_release(gate_external):
    gate_external.on_estop_request("button", 0.0)
    out = gate_external.on_release_request("r1", 0.1)
    assert "release" not in ports(out)
    assert status_of(out)["last_drop"] == "release_is_external"
    assert gate_external.latched


def test_external_mode_unlatches_when_adapter_clears(gate_external):
    out = gate_external.on_estop_request("button", 0.0)
    assert "estop" in ports(out) and "halt" in ports(out)
    assert gate_external.latched
    # the adapter has not reported the estop yet: a clear status must not unlatch
    gate_external.on_arm_status(_status(), 0.05)
    assert gate_external.latched
    gate_external.on_arm_status(_status(estop=EstopState("button", "issued")), 0.1)
    assert gate_external.latched
    gate_external.on_arm_status(_status(), 0.2)
    assert not gate_external.latched


def test_adapter_side_estop_latches_gate(gate):
    out = gate.on_arm_status(_status(estop=EstopState("overtemp", "issued")), 0.0)
    assert gate.latched
    assert dict(out)["halt"] == {"reason": "estop:overtemp"}
    assert "estop" not in ports(out)  # the adapter already has it
    assert ports(gate.on_setpoint(_sp(gate), 0.1)) == ["halt"]
    assert "estop" not in ports(gate.tick(0.5))  # never re-sent: the adapter reported it


def test_adapter_side_estop_latches_gate_external(gate_external):
    gate_external.on_arm_status(_status(estop=EstopState("fault", "issued")), 0.0)
    assert gate_external.latched


def test_out_of_limits_setpoint_dropped(gate):
    out = gate.on_setpoint(_sp(gate, offset=5.0), 0.0)
    assert out == []
    st = status_of(gate.tick(0.3))
    assert st["dropped"] == 1 and "limit" in st["last_drop"]
    assert not gate.latched


def test_bad_setpoints_dropped(gate):
    good = _sp(gate)
    c, t = next(iter(good.chains.items()))
    bad_names = Setpoint(1, 0.1, {c: ChainTarget(("nope",) + t.names[1:], t.position)})
    assert gate.on_setpoint(bad_names, 0.0) == []
    nan = Setpoint(1, 0.1, {c: ChainTarget(t.names, (float("nan"),) + t.position[1:])})
    assert gate.on_setpoint(nan, 0.1) == []
    assert gate.on_setpoint(Setpoint(1, 0.1, {}), 0.2) == []
    assert status_of(gate.tick(0.3))["dropped"] == 3


def test_reordered_setpoint_passes(gate):
    good = _sp(gate)
    c, t = next(iter(good.chains.items()))
    rev = Setpoint(1, 0.1, {c: ChainTarget(t.names[::-1], t.position[::-1])})
    assert gate.on_setpoint(rev, 0.0) == [("joint_setpoint", rev)]


def test_out_of_limits_trajectory_dropped(gate):
    assert gate.on_trajectory(_traj(gate, value=5.0), 0.0) == []
    assert "limit" in status_of(gate.tick(0.3))["last_drop"]


def test_trajectory_with_foreign_chain_dropped(gate):
    tr = _traj(gate)
    bad = Trajectory(tr.id, tr.timing, tr.goal_tolerance, tr.goal_time_tolerance, {"other": ("a",)},
                     (TrajPoint(0.0, {"other": (0.0,)}),))
    assert gate.on_trajectory(bad, 0.0) == []


def test_stop_request_forwards_stop_and_halt_without_latch(gate):
    out = gate.on_stop_request("s1", 0.0)
    assert dict(out)["stop"] == {"id": "s1"}
    assert dict(out)["halt"] == {"reason": "stop:s1"}
    assert not gate.latched
    gate.on_arm_status(_status(stop=Ack("s1", "confirmed")), 0.05)  # the stop is answered: motion flows again
    sp = _sp(gate)
    assert gate.on_setpoint(sp, 0.1) == [("joint_setpoint", sp)]


def test_executor_input_closed_sends_stop(gate):
    out = gate.on_input_closed("setpoint_in", 0.0)
    assert dict(out)["stop"] == {"id": "upstream_lost:setpoint_in"}
    out = gate.on_input_closed("trajectory_in", 0.1)
    assert dict(out)["stop"] == {"id": "upstream_lost:trajectory_in"}
    assert gate.on_input_closed("tick", 0.2) == []


def test_estop_request_in_external_mode_still_forwards(gate_external):
    out = gate_external.on_estop_request("x", 0.0)
    assert dict(out)["estop"] == {"reason": "x"}


def test_gate_status_relays_adapter_and_heartbeats(gate):
    out = gate.tick(0.0)
    st = status_of(out)
    assert st["mode"] == "local" and st["adapter"] is None and st["dropped"] == 0 and st["latched"] is False
    assert set(st) == {"stamp", "mode", "latched", "latch_reason", "dropped", "last_drop", "adapter"}
    assert gate.tick(0.1) == []
    assert ports(gate.tick(0.2)) == ["gate_status"]
    out = gate.on_arm_status(_status(stop=Ack("s1", "confirmed")), 0.25)
    st = status_of(out)  # a change goes out at once
    assert st["adapter"]["stop"] == {"id": "s1", "state": "confirmed"}
    json.dumps(st)


def test_adapter_status_repeats_do_not_spam(gate):
    gate.tick(0.0)
    gate.on_arm_status(_status(), 0.01)
    assert gate.on_arm_status(_status(), 0.02) == []


class FakeNode:
    def __init__(self):
        self.sent = []

    def send_output(self, port, data):
        self.sent.append((port, bytes(data.to_pylist())))


def _ev(id, obj):
    import pyarrow as pa
    raw = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
    return {"type": "INPUT", "id": id, "value": pa.array(list(raw), type=pa.uint8())}


def test_node_malformed_estop_latches_and_forwards(gate):
    from dora_moveit.safety.arm_gate import run
    node = FakeNode()
    run(node, gate, [_ev("estop_request", b"not json")], clock=lambda: 0.0)
    sent = dict(node.sent)
    assert json.loads(sent["estop"]) == {"reason": "malformed_estop"}
    assert json.loads(sent["halt"]) == {"reason": "estop:malformed_estop"}
    assert gate.latched


def test_node_input_closed_and_stop(gate):
    from dora_moveit.safety.arm_gate import run
    node = FakeNode()
    run(node, gate, [{"type": "INPUT_CLOSED", "id": "trajectory_in"}, _ev("stop_request", {"id": "a"})],
        clock=lambda: 0.0)
    stops = [json.loads(d) for p, d in node.sent if p == "stop"]
    assert stops == [{"id": "upstream_lost:trajectory_in"}, {"id": "a"}]


def test_node_failed_sends_stop_per_affected_input(gate):
    from dora_moveit.safety.arm_gate import run
    node = FakeNode()
    run(node, gate, [{"type": "NODE_FAILED", "affected_input_ids": ["setpoint_in", "trajectory_in"]},
                     {"type": "NODE_FAILED"}], clock=lambda: 0.0)
    stops = [json.loads(d) for p, d in node.sent if p == "stop"]
    assert stops == [{"id": "upstream_lost:setpoint_in"}, {"id": "upstream_lost:trajectory_in"}]


def test_in_flight_setpoint_after_stop_is_dropped(gate):
    gate.on_stop_request("s1", 0.0)
    assert gate.on_setpoint(_sp(gate), 0.02) == [("halt", {"reason": "stop_pending"})]
    assert gate.on_trajectory(_traj(gate), 0.03) == [("halt", {"reason": "stop_pending"})]
    st = status_of(gate.tick(0.3))
    assert st["last_drop"] == "stop_pending" and st["dropped"] == 2


def test_motion_passes_after_adapter_confirms_stop(gate):
    gate.on_stop_request("s1", 0.0)
    gate.on_arm_status(_status(stop=Ack("s1", "issued")), 0.1)
    assert ports(gate.on_setpoint(_sp(gate), 0.15)) == ["halt"]
    gate.on_arm_status(_status(stop=Ack("other", "confirmed")), 0.2)
    assert ports(gate.on_setpoint(_sp(gate), 0.21)) == ["halt"]
    gate.on_arm_status(_status(stop=Ack("s1", "confirmed")), 0.3)
    sp = _sp(gate)
    assert gate.on_setpoint(sp, 0.31) == [("joint_setpoint", sp)]


def test_motion_passes_after_stop_failed_too(gate):
    gate.on_stop_request("s1", 0.0)
    gate.on_arm_status(_status(stop=Ack("s1", "failed")), 0.1)
    assert len(gate.on_setpoint(_sp(gate), 0.2)) == 1


def test_stop_hold_releases_after_timeout(gate):
    gate.on_stop_request("s1", 0.0)
    assert ports(gate.on_setpoint(_sp(gate), 2.4)) == ["halt"]
    sp = _sp(gate)
    assert gate.on_setpoint(sp, 2.6) == [("joint_setpoint", sp)]
    assert status_of(gate.tick(2.7))["last_drop"] == "stop_unanswered"


# ---------------------------------------------------------------- the hold follows the adapter's own stop timer

def test_hold_lasts_while_a_late_stop_is_reported_issued(gate):
    # the stop reaches the adapter 1.0 s after the gate sent it; the adapter's 2.0 s timer runs from there
    gate.on_stop_request("s1", 0.0)
    gate.on_arm_status(_status(stop=Ack("s1", "issued")), 1.0)
    for t in (2.4, 2.6, 2.8, 3.0, 3.4):  # past the 2.5 s deadline counted from sending
        assert gate.on_setpoint(_sp(gate), t) == [("halt", {"reason": "stop_pending"})]
        assert gate.on_trajectory(_traj(gate), t) == [("halt", {"reason": "stop_pending"})]
    assert status_of(gate.tick(3.41))["last_drop"] == "stop_pending"
    gate.on_arm_status(_status(stop=Ack("s1", "failed")), 3.45)
    sp = _sp(gate)
    assert gate.on_setpoint(sp, 3.46) == [("joint_setpoint", sp)]


def test_hold_lasts_until_a_late_stop_is_confirmed(gate):
    gate.on_stop_request("s1", 0.0)
    gate.on_arm_status(_status(stop=Ack("s1", "issued")), 0.9)
    assert ports(gate.on_setpoint(_sp(gate), 2.7)) == ["halt"]
    gate.on_arm_status(_status(stop=Ack("s1", "confirmed")), 2.8)
    assert ports(gate.on_setpoint(_sp(gate), 2.81)) == ["joint_setpoint"]


def test_hold_after_an_issued_report_is_still_bounded(gate):
    # only the first report moves the deadline: report time + stop_confirm_timeout_s + 0.5 s
    gate.on_stop_request("s1", 0.0)
    gate.on_arm_status(_status(stop=Ack("s1", "issued")), 1.0)
    gate.on_arm_status(_status(stop=Ack("s1", "issued")), 2.0)
    assert ports(gate.on_setpoint(_sp(gate), 3.45)) == ["halt"]
    assert ports(gate.on_setpoint(_sp(gate), 3.55)) == ["joint_setpoint"]
    assert status_of(gate.tick(3.6))["last_drop"] == "stop_unanswered"


def test_an_early_report_never_shortens_the_hold(gate):
    gate.on_stop_request("s1", 1.0)
    gate.on_arm_status(_status(stop=Ack("s1", "issued")), 0.5)  # a report stamped before sending (odd clock)
    assert ports(gate.on_setpoint(_sp(gate), 3.45)) == ["halt"]
    assert ports(gate.on_setpoint(_sp(gate), 3.55)) == ["joint_setpoint"]


def test_unanswered_stop_keeps_the_deadline_from_sending(gate):
    gate.on_stop_request("s1", 0.0)
    gate.on_arm_status(_status(stop=Ack("other", "issued")), 1.0)  # another id is not a report of s1
    assert ports(gate.on_setpoint(_sp(gate), 2.45)) == ["halt"]
    sp = _sp(gate)
    assert gate.on_setpoint(sp, 2.55) == [("joint_setpoint", sp)]
    assert status_of(gate.tick(2.6))["last_drop"] == "stop_unanswered"


def test_a_report_after_the_deadline_does_not_hold_again(gate):
    gate.on_stop_request("s1", 0.0)
    assert ports(gate.on_setpoint(_sp(gate), 2.55)) == ["joint_setpoint"]  # stop_unanswered
    gate.on_arm_status(_status(stop=Ack("s1", "issued")), 2.6)
    assert ports(gate.on_setpoint(_sp(gate), 2.7)) == ["joint_setpoint"]


def test_gate_forwards_no_setpoint_the_adapter_drops_for_a_late_stop(parts):
    """Gate and SetpointAdapterCore on one clock: the stop reaches the adapter 1.0 s late and the arm is pushed
    (0.2 rad/s measured), so the stop never confirms. The executor streams setpoints from 2.6 s on. Every setpoint
    the gate forwards must be one the adapter follows; before, those between 2.5 s and 3.0 s were dropped by the
    adapter without a halt, and the first one followed after the stop failed lay mid-path."""
    from dora_moveit.controller.adapter_core import SetpointAdapterCore

    gate, spec, lower, upper = parts
    core = SetpointAdapterCore(spec, lower, upper)
    q = {c: np.zeros(len(n)) for c, n in spec.items()}
    v = {c: np.full(len(n), 0.2) for c, n in spec.items()}
    gate.on_stop_request("s1", 0.0)
    forwarded, dropped_by_adapter, halts = [], [], 0
    for k in range(1, 251):  # 20 ms steps to 5.0 s
        t = round(0.02 * k, 3)
        core.on_state(q, v, t)
        if k == 50:
            core.on_stop("s1", t)  # t = 1.0 s
        gate.on_arm_status(core.status(t), t)
        gate.tick(t)
        if t >= 2.6:
            for port, msg in gate.on_setpoint(_sp(gate, offset=0.01 * (k - 129), seq=k), t):
                if port == "halt":
                    halts += 1
                elif port == "joint_setpoint":
                    (dropped_by_adapter if core.stop_pending(t) else forwarded).append(t)
                    core.on_setpoint(msg, t)
    assert dropped_by_adapter == []
    assert halts > 0 and forwarded and min(forwarded) > 3.0
    assert core.status(5.0).stop == Ack("s1", "failed")


# ---------------------------------------------------------------- halt on held-back motion (C1)

def test_every_dropped_motion_is_halted(gate):
    # no rate limit: a second execution right after the first must be ended too (see test_gate_executor.py)
    gate.on_stop_request("s1", 0.0)
    for t in [0.02 * k for k in range(1, 30)]:
        assert gate.on_setpoint(_sp(gate), t) == [("halt", {"reason": "stop_pending"})]
    gate.on_arm_status(_status(stop=Ack("s1", "confirmed")), 0.7)
    gate.on_estop_request("x", 0.8)
    assert gate.on_trajectory(_traj(gate), 1.2) == [("halt", {"reason": "estop_latched"})]


def test_bad_expires_in_dropped(gate):
    for e in (0.0, -0.1, 1.5, float("inf"), float("nan")):
        sp = Setpoint(1, e, _sp(gate).chains)
        assert gate.on_setpoint(sp, 0.0) == []
    assert "bad_expires_in" in status_of(gate.tick(0.3))["last_drop"]


# ---------------------------------------------------------------- re-send until acknowledged (I3)

def _sent(out, port):
    return [m for p, m in out if p == port]


def test_estop_resent_until_adapter_reports_it(gate):
    gate.on_estop_request("button", 0.0)
    estops = []
    for k in range(1, 13):  # 50 ms gate ticks to 0.6 s
        estops += [(round(0.05 * k, 3), m) for m in _sent(gate.tick(0.05 * k), "estop")]
    assert [t for t, _ in estops] == [0.2, 0.4, 0.6] and all(m == {"reason": "button"} for _, m in estops)
    gate.on_arm_status(_status(estop=EstopState("button", "issued")), 0.62)
    assert not any(_sent(gate.tick(0.65 + 0.05 * k), "estop") for k in range(10))


def test_estop_resent_in_external_mode_too(gate_external):
    gate_external.on_estop_request("x", 0.0)
    assert _sent(gate_external.tick(0.2), "estop") == [{"reason": "x"}]
    gate_external.on_arm_status(_status(estop=EstopState("x", "issued")), 0.25)
    assert _sent(gate_external.tick(0.45), "estop") == []


def test_no_estop_resend_after_release(gate):
    gate.on_estop_request("button", 0.0)
    gate.on_arm_status(_status(estop=EstopState("button", "confirmed")), 0.1)
    gate.on_release_request("r1", 0.2)
    gate.on_arm_status(_status(release=Ack("r1", "done")), 0.3)
    assert not gate.latched
    assert not any(_sent(gate.tick(0.35 + 0.05 * k), "estop") for k in range(10))


def test_stop_resent_with_same_id_until_terminal(gate):
    gate.on_stop_request("s1", 0.0)
    stops = []
    for k in range(1, 9):
        stops += [(round(0.05 * k, 3), m) for m in _sent(gate.tick(0.05 * k), "stop")]
    assert [t for t, _ in stops] == [0.2, 0.4] and all(m == {"id": "s1"} for _, m in stops)
    gate.on_arm_status(_status(stop=Ack("other", "confirmed")), 0.41)  # another id is not a report of s1
    assert _sent(gate.tick(0.6), "stop") == [{"id": "s1"}]
    gate.on_arm_status(_status(stop=Ack("s1", "confirmed")), 0.85)
    assert not any(_sent(gate.tick(0.9 + 0.05 * k), "stop") for k in range(10))


def test_no_stop_resend_once_adapter_reports_the_id_issued(gate):
    gate.on_stop_request("s1", 0.0)
    gate.on_arm_status(_status(stop=Ack("s1", "issued")), 0.1)
    assert not any(_sent(gate.tick(0.05 * k), "stop") for k in range(1, 40))
    # the hold itself goes on until a terminal state
    assert gate.on_setpoint(_sp(gate), 1.0) == [("halt", {"reason": "stop_pending"})]


def test_stop_resend_ends_with_the_hold_timeout(gate):
    gate.on_stop_request("s1", 0.0)
    t, stops = 0.0, []
    while t < 4.0:
        t = round(t + 0.05, 3)
        stops += [t for _ in _sent(gate.tick(t), "stop")]
    hold = 2.0 + 0.5  # stop_confirm_timeout_s + STOP_ANSWER_MARGIN_S
    assert stops and max(stops) < hold and min(stops) == pytest.approx(0.2)
    assert len(stops) == pytest.approx(hold / 0.2 - 1, abs=1)


def test_upstream_lost_stop_resent(gate):
    gate.on_input_closed("setpoint_in", 0.0)
    assert _sent(gate.tick(0.2), "stop") == [{"id": "upstream_lost:setpoint_in"}]


# ------------------------------------------------------------ cancel_through (plan request ids)

def test_stop_request_cancel_through_reaches_halt(gate):
    out = gate.on_stop_request("s1", 0.0, cancel_through=7)
    assert ("stop", {"id": "s1"}) in out and ("halt", {"reason": "stop:s1", "cancel_through": 7}) in out


def test_estop_request_cancel_through_reaches_halt(gate):
    out = gate.on_estop_request("r", 0.0, cancel_through=7)
    assert ("estop", {"reason": "r"}) in out and ("halt", {"reason": "estop:r", "cancel_through": 7}) in out


def test_stop_request_without_cancel_through_unchanged(gate):
    out = gate.on_stop_request("s1", 0.0)
    assert dict(out)["stop"] == {"id": "s1"}
    assert dict(out)["halt"] == {"reason": "stop:s1"}
    out = gate.on_estop_request("r", 0.1)
    assert dict(out)["halt"] == {"reason": "estop:r"}


def test_node_stop_and_estop_requests_pass_cancel_through(gate):
    from dora_moveit.safety.arm_gate import run
    node = FakeNode()
    run(node, gate, [_ev("stop_request", {"id": "a", "cancel_through": 3}),
                     _ev("estop_request", {"reason": "op", "cancel_through": 4})], clock=lambda: 0.0)
    sent = [(p, json.loads(d)) for p, d in node.sent if p in ("stop", "estop", "halt")]
    assert sent == [("stop", {"id": "a"}), ("halt", {"reason": "stop:a", "cancel_through": 3}),
                    ("estop", {"reason": "op"}), ("halt", {"reason": "estop:op", "cancel_through": 4})]


def test_node_malformed_cancel_through_still_stops(gate):
    from dora_moveit.safety.arm_gate import run
    node = FakeNode()
    run(node, gate, [_ev("stop_request", {"id": "a", "cancel_through": -1}),
                     _ev("estop_request", {"reason": "op", "cancel_through": "4"})], clock=lambda: 0.0)
    sent = [(p, json.loads(d)) for p, d in node.sent if p in ("stop", "estop", "halt")]
    assert sent == [("stop", {"id": "malformed_stop"}), ("halt", {"reason": "stop:malformed_stop"}),
                    ("estop", {"reason": "malformed_estop"}), ("halt", {"reason": "estop:malformed_estop"})]
    assert gate.latched


# ---------------------------------------------------------------- gripper

def _ee(raw):
    import pyarrow as pa
    return pa.array(list(raw), type=pa.uint8())


def _gripper_status(state="moving", position=0.5):
    return ArmStatus(0.0, "1.1", "setpoint", None, True, None, None, None, None, None,
                     EndEffectorState("gripper", position, 1.0, "g", state, None))


def test_gripper_command_forwarded(gate):
    out = gate.on_end_effector(_ee(b'{"id": "g", "position": 0.0, "effort": null}'), 0.0)
    assert [(p, m) for p, m in out if p == "end_effector"] == [("end_effector", EndEffectorCommand("g", 0.0, None))]


def test_gripper_command_dropped_while_latched(gate):
    gate.on_estop_request("x", 0.0)
    out = gate.on_end_effector(_ee(b'{"id": "g", "position": 1.0, "effort": null}'), 0.1)
    assert [p for p, _ in out if p in ("end_effector", "halt")] == []
    assert status_of(out)["end_effector_dropped"] == {"id": "g", "reason": "estop_latched"}
    assert gate.last_drop == "end_effector:estop_latched" and gate.dropped == 1
    assert gate.latched is True


def test_gripper_command_dropped_while_stop_pending_then_forwarded(gate):
    gate.on_stop_request("s1", 0.0)
    out = gate.on_end_effector(_ee(b'{"id": "g1", "position": 1.0, "effort": null}'), 0.1)
    assert [p for p, _ in out if p in ("end_effector", "halt")] == []
    assert gate._status()["end_effector_dropped"] == {"id": "g1", "reason": "stop_pending"}
    assert gate._stop_id == "s1"
    gate.on_arm_status(_status(stop=Ack("s1", "confirmed")), 0.2)
    out = gate.on_end_effector(_ee(b'{"id": "g2", "position": 1.0, "effort": null}'), 0.3)
    assert ("end_effector", EndEffectorCommand("g2", 1.0, None)) in out


def test_malformed_gripper_command_dropped_not_forwarded(gate):
    out = gate.on_end_effector(_ee(b'{"id": "g", "position": 1.5, "effort": null}'), 0.0)
    assert not [p for p, _ in out if p == "end_effector"]
    assert gate._status()["end_effector_dropped"] == {"id": "g", "reason": "malformed:out_of_range"}
    out = gate.on_end_effector(_ee(b"not json"), 0.1)
    assert gate._status()["end_effector_dropped"] == {"id": None, "reason": "malformed:format"}
    assert status_of(out)["end_effector_dropped"]["reason"] == "malformed:format"


def test_gate_status_without_gripper_is_unchanged(gate):
    gate.on_arm_status(_status(), 0.0)
    s = gate._status()
    assert "end_effector_dropped" not in s and "end_effector" not in s["adapter"]


def test_gate_status_reports_adapter_gripper(gate):
    out = gate.on_arm_status(_gripper_status("moving"), 0.0)
    assert status_of(out)["adapter"]["end_effector"] == {
        "kind": "gripper", "position": 0.5, "target": 1.0, "id": "g", "state": "moving", "fault": None}
    out = gate.on_arm_status(_gripper_status("reached"), 0.01)
    assert status_of(out)["adapter"]["end_effector"]["state"] == "reached"
    assert gate.on_arm_status(_gripper_status("reached"), 0.02) == []


def test_handle_event_routes_end_effector_in(gate):
    from dora_moveit.safety.arm_gate import handle_event
    node = FakeNode()
    handle_event(node, gate, _ev("end_effector_in", {"id": "g", "position": 0.2, "effort": None}), 0.0)
    sent = [(p, json.loads(d)) for p, d in node.sent if p == "end_effector"]
    assert sent == [("end_effector", {"id": "g", "position": 0.2, "effort": None})]


def test_gripper_position_alone_waits_for_the_heartbeat(gate):
    gate.tick(0.0)
    assert ports(gate.on_arm_status(_gripper_status("moving", 0.5), 0.01)) == ["gate_status"]
    assert gate.on_arm_status(_gripper_status("moving", 0.6), 0.02) == []  # the measured position alone
    out = gate.on_arm_status(_gripper_status("reached", 0.98), 0.03)       # a state change goes out at once
    assert status_of(out)["adapter"]["end_effector"]["position"] == 0.98
    gate.on_arm_status(_gripper_status("reached", 0.99), 0.04)
    st = status_of(gate.tick(0.25))                                        # the heartbeat carries the latest
    assert st["adapter"]["end_effector"]["position"] == 0.99
