"""Reference stand-in nodes, driven without dora: events in, outputs recorded, fake clock.

Every bad variant (REF_FAULT) is run next to the good stand-in on the same scenario: the good one keeps the
contract, the bad one shows its fault. The L1 checks (Task 4) must tell them apart.
"""

import json
from pathlib import Path
from dora_moveit.conformance import REF_ARM_PACKAGE

import numpy as np
import pyarrow as pa
import pytest

from dora_moveit.controller import reference_setpoint, reference_trajectory
from dora_moveit.controller.messages import (
    DEFAULTS,
    ChainTarget,
    ContractError,
    EndEffectorCommand,
    Setpoint,
    TrajPoint,
    Trajectory,
    chain_spec,
    decode_state,
    decode_status,
    encode,
    encode_estop,
    encode_request,
)
from dora_moveit.controller.sim_arm import SimArm
from dora_moveit.controller.truth import TruthLog, read_end_effector_truth, read_truth
from dora_moveit.description.arm import load_arm_description

REPO = Path(__file__).resolve().parents[3]
REF_ARM = REF_ARM_PACKAGE / "arms" / "ref_arm.arm.yaml"
DT = 0.01


# ---------------------------------------------------------------- harness

class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _ev(event_id, value=None):
    return {"type": "INPUT", "id": event_id, "value": pa.array([], type=pa.null()) if value is None else value,
            "metadata": {}}


def setpoint_ev(q, expires_in=DEFAULTS.setpoint_expiry_s, seq=1):
    return _ev("joint_setpoint", encode(Setpoint(seq, expires_in, {"main": ChainTarget(NAMES, tuple(map(float, q)))})))


def trajectory_ev(id, times, qs, goal_tolerance=0.02, goal_time_tolerance=2.0):
    pts = tuple(TrajPoint(float(t), {"main": tuple(map(float, q))}) for t, q in zip(times, qs))
    return _ev("joint_trajectory", encode(Trajectory(id, "exact", goal_tolerance, goal_time_tolerance,
                                                     {"main": NAMES}, pts)))


def u8(raw: bytes):
    return pa.array(list(raw), type=pa.uint8())


class Run:
    """One stand-in run: ``at(t)`` gives the extra events delivered just before the tick at time t (s from start)."""

    def __init__(self, module, tmp_path, duration, at=None, fault="", pose=None, extra_env=None):
        self.clock = Clock()
        self.t0 = self.clock.t
        self.truth_path = tmp_path / f"truth_{module.__name__.rsplit('.', 1)[1]}_{fault or 'good'}.jsonl"
        if self.truth_path.exists():
            self.truth_path.unlink()
        env = {"ROBOT_DESCRIPTION": str(REF_ARM), "ARM_TRUTH_LOG": str(self.truth_path), "REF_FAULT": fault}
        if pose:
            env["REF_INITIAL_POSE"] = pose
        env.update(extra_env or {})
        self.states, self.statuses, self.raw_statuses = [], [], []
        module.run(self._events(duration, at), self._out, env, self.clock, wall=self.clock)
        self.truth = [(t - self.t0, c["main"]) for t, c in read_truth(self.truth_path)]

    def _events(self, duration, at):
        n = int(round(duration / DT))
        for k in range(n + 1):
            self.clock.t = self.t0 + k * DT
            for e in (at(round(k * DT, 6)) if at else []) or []:
                yield e
            yield _ev("tick")
        yield {"type": "STOP"}

    def _out(self, port, value):
        rel = self.clock.t - self.t0
        if port == "arm_joint_state":
            self.states.append((rel, decode_state(value)))
        elif port == "arm_status":
            self.raw_statuses.append((rel, json.loads(bytes(value.to_pylist()))))
            try:
                self.statuses.append((rel, decode_status(value)))
            except ContractError:  # fault stamp_unstamped_stop: the codec refuses what the stand-in sends
                pass
        else:
            raise AssertionError(f"unexpected output {port}")

    def q_at(self, t):
        return next(q for tt, q in self.truth if tt >= t - 1e-9)

    def first_status(self, pred):
        return next(((t, s) for t, s in self.statuses if pred(s)), (None, None))

    def moved_after(self, t):
        q = self.q_at(t)
        return max(float(np.max(np.abs(qq - q))) for tt, qq in self.truth if tt >= t)


DESC = load_arm_description(REF_ARM)
NAMES = chain_spec(DESC)["main"]
HOME = np.array(DESC.chains[0].named_poses["home"])
LOWER = np.array([j.lower for j in DESC.chains[0].joints])
UPPER = np.array([j.upper for j in DESC.chains[0].joints])
TARGET = HOME + np.array([0.3, 0.3, -0.3, 0.3])  # inside the limits
FAR = HOME + np.array([1.5, 1.2, -1.5, 1.5])  # inside the limits, far away


def stream(q, start=0.0, end=99.0, every=0.02):
    """Fresh setpoints every ``every`` s between ``start`` and ``end``."""
    def at(t):
        k = round((t - start) / every, 6)
        if start - 1e-9 <= t <= end and abs(k - round(k)) < 1e-6:
            return [setpoint_ev(q, seq=int(round(k)))]
        return []
    return at


def combine(*fs):
    return lambda t: [e for f in fs for e in (f(t) or [])]


def once(when, *events):
    return lambda t: list(events) if abs(t - when) < 1e-6 else []


# ---------------------------------------------------------------- reference arm, sim, truth

def test_ref_arm_description_loads():
    assert [c.name for c in DESC.chains] == ["main"]
    joints = DESC.chains[0].joints
    assert [j.name for j in joints] == ["j1", "j2", "j3", "j4"]
    assert len({(j.lower, j.upper) for j in joints}) == 4
    assert sum(j.acceleration is None for j in joints) == 1
    header = REF_ARM.read_text().splitlines()[0].lower()
    assert "invented" in header and "not any real hardware" in header
    mid = (LOWER + UPPER) / 2
    assert np.max(np.abs(mid - HOME)) > 0.2  # boot_motion must be visible


def test_sim_arm_respects_velocity_and_acceleration():
    v_max = np.array([1.0, 2.0])
    arm = SimArm(2, v_max, np.zeros(2), tau=0.05)
    prev_v = np.zeros(2)
    for _ in range(300):
        q, v = arm.step(np.array([5.0, -5.0]), DT)
        assert np.all(np.abs(v) <= v_max + 1e-12)
        assert np.all(np.abs(v - prev_v) <= v_max / 0.05 * DT + 1e-9)
        prev_v = v
    for _ in range(500):
        q, v = arm.step(np.array([0.2, 0.1]), DT)
    assert np.allclose(q, [0.2, 0.1], atol=1e-4) and np.all(np.abs(v) < 1e-3)


def test_sim_arm_without_target_stays_still():
    arm = SimArm(2, np.ones(2), np.array([0.1, 0.2]))
    for _ in range(100):
        q, v = arm.step(None, DT)
    assert np.array_equal(q, [0.1, 0.2]) and np.array_equal(v, [0.0, 0.0])


def test_truth_log_roundtrip(tmp_path):
    p = tmp_path / "truth.jsonl"
    log = TruthLog(p)
    log.write(1.0, {"main": np.array([0.1, 0.2])})
    log.write(1.01, {"main": np.array([0.15, 0.25])})
    log.close()
    first = json.loads(p.read_text().splitlines()[0])
    assert first == {"t": 1.0, "chains": {"main": [0.1, 0.2]}}
    rows = read_truth(p)
    assert [t for t, _ in rows] == [1.0, 1.01] and np.allclose(rows[1][1]["main"], [0.15, 0.25])
    TruthLog(None).write(1.0, {"main": np.zeros(2)})  # no path: nothing written, no error


def test_unknown_fault_name_rejected(tmp_path):
    with pytest.raises(ValueError, match="REF_FAULT"):
        Run(reference_setpoint, tmp_path, 0.1, fault="no_such_fault")
    with pytest.raises(ValueError, match="REF_FAULT"):
        Run(reference_setpoint, tmp_path, 0.1, fault="success_before_arrival")
    with pytest.raises(ValueError, match="REF_FAULT"):
        Run(reference_trajectory, tmp_path, 0.1, fault="ignore_expiry")


# ---------------------------------------------------------------- good stand-ins

@pytest.mark.parametrize("module", [reference_setpoint, reference_trajectory])
def test_reference_setpoint_boot_still(module, tmp_path):
    r = Run(module, tmp_path, 2.0)
    assert len(r.truth) >= 200
    assert np.allclose(r.truth[0][1], HOME)
    assert max(float(np.max(np.abs(q - HOME))) for _, q in r.truth) < 1e-6
    # state at every tick (100 Hz), status at least every 0.2 s
    assert len(r.states) >= 200
    times = [t for t, _ in r.statuses]
    assert times[0] < 0.05 and max(np.diff(times)) <= DEFAULTS.status_max_interval_s
    st = r.statuses[-1][1]
    assert st.estop is None and st.stop is None and st.fault is None
    assert st.mode == ("setpoint" if module is reference_setpoint else "trajectory")


def test_initial_pose_from_env(tmp_path):
    r = Run(reference_setpoint, tmp_path, 0.2, pose="ready")
    assert np.allclose(r.truth[0][1], DESC.chains[0].named_poses["ready"])


def test_reference_setpoint_follows_and_logs_truth(tmp_path):
    r = Run(reference_setpoint, tmp_path, 2.0, at=stream(TARGET, start=0.1))
    assert np.allclose(r.q_at(2.0), TARGET, atol=0.005)
    # reported state is the truth, in the description's names, with a measured velocity
    t, st = r.states[-1]
    c = st.chains["main"]
    assert c.names == NAMES and np.allclose(c.position, r.truth[-1][1])
    assert c.velocity is not None and all(v is not None for v in c.velocity)
    # velocity matches the truth log's motion
    mid = [s for tt, s in r.states if 0.3 < tt < 0.4]
    qs = np.array([s.chains["main"].position for s in mid])
    vs = np.array([s.chains["main"].velocity for s in mid])
    assert np.allclose(np.diff(qs, axis=0) / DT, vs[1:], atol=1e-6)
    assert np.max(np.abs(vs)) > 0.1
    assert r.statuses[-1][1].fault is None


def test_reference_setpoint_expiry_stops(tmp_path):
    r = Run(reference_setpoint, tmp_path, 2.0, at=once(0.1, setpoint_ev(FAR, expires_in=0.1)))
    assert r.moved_after(0.5) < 1e-3
    assert r.moved_after(0.0) < 0.5  # FAR is 1.5 rad away; j4 runs 3 rad/s for the 0.1 s


def test_reference_setpoint_refuses_and_reports(tmp_path):
    out = HOME.copy()
    out[0] = UPPER[0] + 0.1
    at = combine(stream(TARGET, start=0.1, end=0.3), once(0.32, setpoint_ev(out)),
                 once(0.5, _ev("joint_setpoint", u8(b'{"seq": 1, "expires_in": 0.1, "chains": NaN}'))))
    r = Run(reference_setpoint, tmp_path, 1.0, at=at)
    t, s = r.first_status(lambda s: s.fault == "setpoint_refused:limits")
    assert t is not None and t < 0.34
    assert np.max(r.truth[-1][1] - UPPER) < 0
    t2, _ = r.first_status(lambda s: s.fault and s.fault.startswith("setpoint_refused:") and s.fault != "setpoint_refused:limits")
    assert t2 is not None


def test_reference_setpoint_stop_estop_release(tmp_path):
    at = combine(stream(FAR, start=0.1, end=0.3),
                 once(0.3, _ev("stop", encode_request("s1"))),
                 stream(FAR, start=0.8, end=1.5),  # newer than the stop: followed again
                 once(1.0, _ev("estop", encode_estop("op"))),  # the setpoints until 1.5 are dropped
                 once(1.6, _ev("release", encode_request("r1"))),
                 stream(TARGET, start=2.0, end=3.0))
    r = Run(reference_setpoint, tmp_path, 3.5, at=at)
    t_issued, _ = r.first_status(lambda s: s.stop and s.stop.state == "issued")
    t_conf, _ = r.first_status(lambda s: s.stop and s.stop.state == "confirmed")
    assert abs(t_issued - 0.3) < 1e-6 and 0.3 < t_conf < 0.3 + DEFAULTS.stop_confirm_timeout_s
    assert r.moved_after(t_conf) > 0.1 and max(  # held until the new setpoints at 0.8
        float(np.max(np.abs(q - r.q_at(t_conf)))) for t, q in r.truth if t_conf <= t < 0.8) < 0.01
    t_ei, _ = r.first_status(lambda s: s.estop and s.estop.state == "issued")
    t_e, _ = r.first_status(lambda s: s.estop and s.estop.state == "confirmed")
    assert abs(t_ei - 1.0) < 1e-6 and t_e is not None
    assert max(float(np.max(np.abs(q - r.q_at(t_e)))) for t, q in r.truth if t_e <= t <= 1.95) < 0.01
    t_rel, s_rel = r.first_status(lambda s: s.release is not None)
    assert abs(t_rel - 1.6) < 1e-6 and s_rel.release.state == "done" and s_rel.estop is None
    assert np.allclose(r.q_at(3.5), TARGET, atol=0.01)


def test_reference_setpoint_upstream_lost(tmp_path):
    # the setpoint source ends (Dora InputClosed) while the arm is moving
    at = combine(stream(FAR, start=0.1, end=0.38), once(0.4, {"type": "INPUT_CLOSED", "id": "joint_setpoint"}))
    r = Run(reference_setpoint, tmp_path, 2.0, at=at)
    t, s = r.first_status(lambda s: s.stop is not None)
    assert abs(t - 0.4) < 1e-6 and s.stop.id == "upstream_lost:joint_setpoint"
    t_c, _ = r.first_status(lambda s: s.stop and s.stop.state == "confirmed")
    assert t_c - 0.4 < DEFAULTS.upstream_lost_s
    # the estop source fails (Dora NodeFailed) while setpoints still come: treated as stop as well
    r2 = Run(reference_setpoint, tmp_path, 2.0, at=combine(
        stream(FAR, start=0.1, end=0.4), once(0.4, {"type": "NODE_FAILED", "affected_input_ids": ["estop"],
                                                    "error": "x", "source_node_id": "gate"})))
    t2, s2 = r2.first_status(lambda s: s.stop is not None)
    assert abs(t2 - 0.4) < 1e-6 and s2.stop.id == "upstream_lost:estop"
    assert r2.moved_after(0.4 + DEFAULTS.upstream_lost_s) < 1e-3


def test_reference_trajectory_succeeds_only_after_arrival(tmp_path):
    at = once(0.1, trajectory_ev("x1", [0.0, 0.5, 1.0], [HOME, (HOME + TARGET) / 2, TARGET]))
    r = Run(reference_trajectory, tmp_path, 3.0, at=at)
    states = [(t, s.execution.state) for t, s in r.statuses if s.execution]
    assert states[0][1] == "accepted"
    assert any(st == "running" for _, st in states)
    t_ok, s_ok = r.first_status(lambda s: s.execution and s.execution.state == "succeeded")
    assert t_ok is not None and t_ok >= 1.1 - 1e-6 and s_ok.execution.id == "x1" and s_ok.timing == "exact"
    assert np.max(np.abs(r.q_at(t_ok) - TARGET)) <= 0.02
    assert np.allclose(r.q_at(3.0), TARGET, atol=0.005)


def test_reference_trajectory_not_arrived_fails(tmp_path):
    # far in 0.1 s: the arm's speed limit makes it impossible
    at = once(0.1, trajectory_ev("x2", [0.0, 0.1], [HOME, FAR], goal_time_tolerance=0.3))
    r = Run(reference_trajectory, tmp_path, 1.5, at=at)
    t, s = r.first_status(lambda s: s.execution and s.execution.state in ("failed", "succeeded"))
    assert s.execution.state == "failed" and s.execution.reason == "not_arrived"
    assert abs(t - (0.1 + 0.1 + 0.3)) < 0.03


def test_reference_trajectory_refused_and_stopped(tmp_path):
    bad = FAR.copy()
    bad[1] = UPPER[1] + 0.5
    at = combine(once(0.1, trajectory_ev("bad", [0.0, 1.0], [HOME, bad])),
                 once(0.2, trajectory_ev("x3", [0.0, 2.0], [HOME, FAR])),
                 once(0.6, _ev("stop", encode_request("s1"))))
    r = Run(reference_trajectory, tmp_path, 2.0, at=at)
    _, s = r.first_status(lambda s: s.execution and s.execution.id == "bad")
    assert s.execution.state == "failed" and s.execution.reason.startswith("refused:")
    t, s = r.first_status(lambda s: s.execution and s.execution.id == "x3" and s.execution.state == "stopped")
    assert abs(t - 0.6) < 1e-6 and s.stop.id == "s1"
    t_c, _ = r.first_status(lambda s: s.stop and s.stop.state == "confirmed")
    assert r.moved_after(t_c) < 0.01


def test_reference_trajectory_repeated_stop_is_one_stop(tmp_path):
    # the gate re-sends a stop with the same id until it is answered; a later copy changes nothing
    at = combine(once(0.1, trajectory_ev("x5", [0.0, 2.0], [HOME, FAR])),
                 once(0.6, _ev("stop", encode_request("s1"))),
                 once(0.8, _ev("stop", encode_request("s1"))),
                 once(1.6, _ev("stop", encode_request("s1"))))
    r = Run(reference_trajectory, tmp_path, 2.5, at=at)
    t_c, _ = r.first_status(lambda s: s.stop and s.stop.state == "confirmed")
    assert t_c is not None and t_c < 1.6
    after = [s.stop.state for t, s in r.statuses if t >= t_c]
    assert set(after) == {"confirmed"}, after  # never back to issued
    assert {s.execution.state for t, s in r.statuses if t >= 0.6} == {"stopped"}
    assert r.moved_after(t_c) < 0.01


def test_reference_trajectory_estop_drops_trajectories(tmp_path):
    at = combine(once(0.1, _ev("estop", encode_estop("op"))),
                 once(0.3, trajectory_ev("x4", [0.0, 0.5], [HOME, TARGET])))
    r = Run(reference_trajectory, tmp_path, 1.5, at=at)
    assert r.moved_after(0.0) < 1e-6
    assert all(s.execution is None for _, s in r.statuses)
    assert r.statuses[-1][1].estop.state == "confirmed"


# ---------------------------------------------------------------- bad variants (each next to the good one)

def test_bad_variant_boot_motion(tmp_path):
    good = Run(reference_setpoint, tmp_path, 2.0)
    bad = Run(reference_setpoint, tmp_path, 2.0, fault="boot_motion")
    assert good.moved_after(0.0) < 1e-6
    assert bad.moved_after(0.0) > 0.05
    assert np.max(np.abs(bad.q_at(0.45) - HOME)) < 1e-9  # the first 0.5 s are still
    bad_t = Run(reference_trajectory, tmp_path, 2.0, fault="boot_motion")
    assert bad_t.moved_after(0.0) > 0.05


def test_bad_variant_ignore_expiry(tmp_path):
    at = once(0.1, setpoint_ev(FAR, expires_in=0.1))
    good = Run(reference_setpoint, tmp_path, 2.0, at=at)
    bad = Run(reference_setpoint, tmp_path, 2.0, at=at, fault="ignore_expiry")
    assert good.moved_after(0.5) < 1e-3
    assert bad.moved_after(0.5) > 0.3


def _stop_scenario(module):
    if module is reference_setpoint:
        return combine(stream(FAR, start=0.1, end=0.4), once(0.4, _ev("stop", encode_request("s1"))))
    return combine(once(0.1, trajectory_ev("x", [0.0, 2.0], [HOME, FAR])), once(0.4, _ev("stop", encode_request("s1"))))


@pytest.mark.parametrize("module", [reference_setpoint, reference_trajectory])
def test_bad_variant_stop_never_confirmed(module, tmp_path):
    good = Run(module, tmp_path, 3.0, at=_stop_scenario(module))
    bad = Run(module, tmp_path, 3.0, at=_stop_scenario(module), fault="stop_never_confirmed")
    assert good.first_status(lambda s: s.stop and s.stop.state == "confirmed")[0] < 0.4 + 2.0
    assert bad.first_status(lambda s: s.stop and s.stop.state == "issued")[0] == pytest.approx(0.4)
    assert bad.first_status(lambda s: s.stop and s.stop.state == "confirmed")[0] is None
    assert bad.moved_after(1.0) < 1e-3  # it does stop, it just never says so


@pytest.mark.parametrize("module", [reference_setpoint, reference_trajectory])
def test_bad_variant_confirm_while_moving(module, tmp_path):
    good = Run(module, tmp_path, 3.0, at=_stop_scenario(module))
    bad = Run(module, tmp_path, 3.0, at=_stop_scenario(module), fault="confirm_while_moving")
    tg, _ = good.first_status(lambda s: s.stop and s.stop.state == "confirmed")
    assert good.moved_after(tg) < 0.01
    tb, _ = bad.first_status(lambda s: s.stop and s.stop.state == "confirmed")
    assert tb == pytest.approx(0.4)
    assert bad.moved_after(tb) > 0.1


@pytest.mark.parametrize("module", [reference_setpoint, reference_trajectory])
def test_bad_variant_estop_not_latched(module, tmp_path):
    if module is reference_setpoint:
        at = combine(once(0.1, _ev("estop", encode_estop("op"))), stream(TARGET, start=0.3, end=1.5))
    else:
        at = combine(once(0.1, _ev("estop", encode_estop("op"))),
                     once(0.3, trajectory_ev("x", [0.0, 0.5], [HOME, TARGET])))
    good = Run(module, tmp_path, 1.5, at=at)
    bad = Run(module, tmp_path, 1.5, at=at, fault="estop_not_latched")
    assert good.moved_after(0.0) < 1e-6 and good.statuses[-1][1].estop is not None
    assert bad.moved_after(0.0) > 0.2 and bad.statuses[-1][1].estop is None


@pytest.mark.parametrize("module", [reference_setpoint, reference_trajectory])
@pytest.mark.parametrize("raw", [b"", b"not json", b'{"why": 1}', b"[1, 2]", b'{"reason": 5}'])
def test_bad_variant_drop_malformed_estop(module, raw, tmp_path):
    motion = stream(FAR, start=0.1, end=2.0) if module is reference_setpoint else once(
        0.1, trajectory_ev("x", [0.0, 2.0], [HOME, FAR]))
    at = combine(motion, once(0.3, _ev("estop", u8(raw))))
    good = Run(module, tmp_path, 1.5, at=at)
    bad = Run(module, tmp_path, 1.5, at=at, fault="drop_malformed_estop")
    t, s = good.first_status(lambda s: s.estop is not None)
    assert t == pytest.approx(0.3) and s.estop.state == "issued"
    assert good.moved_after(0.5) < 1e-3
    assert all(s.estop is None for _, s in bad.statuses)
    assert bad.moved_after(0.5) > 0.1


def test_bad_variant_drop_malformed_estop_keeps_good_estops(tmp_path):
    at = combine(stream(FAR, start=0.1, end=2.0), once(0.3, _ev("estop", encode_estop("op"))))
    bad = Run(reference_setpoint, tmp_path, 1.5, at=at, fault="drop_malformed_estop")
    assert bad.statuses[-1][1].estop.reason == "op"


@pytest.mark.parametrize("module", [reference_setpoint, reference_trajectory])
def test_bad_variant_ignore_limits(module, tmp_path):
    out = HOME.copy()
    out[0] = UPPER[0] + 0.2
    if module is reference_setpoint:
        at = stream(out, start=0.1, end=3.0)
    else:
        at = once(0.1, trajectory_ev("x", [0.0, 1.0], [HOME, out]))
    good = Run(module, tmp_path, 3.0, at=at)
    bad = Run(module, tmp_path, 3.0, at=at, fault="ignore_limits")
    assert max(q[0] for _, q in good.truth) <= UPPER[0]
    assert max(q[0] for _, q in bad.truth) > UPPER[0] + 0.1


def test_bad_variant_success_before_arrival(tmp_path):
    at = once(0.1, trajectory_ev("x", [0.0, 0.5, 1.0], [HOME, (HOME + TARGET) / 2, TARGET]))
    good = Run(reference_trajectory, tmp_path, 3.0, at=at)
    bad = Run(reference_trajectory, tmp_path, 3.0, at=at, fault="success_before_arrival")
    tg, _ = good.first_status(lambda s: s.execution and s.execution.state == "succeeded")
    assert np.max(np.abs(good.q_at(tg) - TARGET)) <= 0.02
    tb, _ = bad.first_status(lambda s: s.execution and s.execution.state == "succeeded")
    assert tb == pytest.approx(1.1, abs=0.015)
    assert np.max(np.abs(bad.q_at(tb) - TARGET)) > 0.1
    assert np.allclose(bad.q_at(3.0), TARGET, atol=0.01)  # it gets there, late


@pytest.mark.parametrize("module", [reference_setpoint, reference_trajectory])
def test_bad_variant_velocity_zero(module, tmp_path):
    at = stream(TARGET, start=0.1) if module is reference_setpoint else once(
        0.1, trajectory_ev("x", [0.0, 1.0], [HOME, TARGET]))
    good = Run(module, tmp_path, 1.0, at=at)
    bad = Run(module, tmp_path, 1.0, at=at, fault="velocity_zero")
    for r, zero in ((good, False), (bad, True)):
        moving = [s.chains["main"] for t, s in r.states if 0.3 < t < 0.5]
        assert np.ptp([c.position[0] for c in moving]) > 0.01  # the arm moves
        speeds = np.abs(np.array([c.velocity for c in moving], dtype=float))
        assert bool(np.max(speeds) == 0.0) is zero
    # and the bad one still stops correctly (it uses its true velocity inside)
    bad_stop = Run(module, tmp_path, 3.0, at=_stop_scenario(module), fault="velocity_zero")
    t, _ = bad_stop.first_status(lambda s: s.stop and s.stop.state == "confirmed")
    assert t is not None and bad_stop.moved_after(t) < 0.01


# ---------------------------------------------------------------- review fixes

def _changes(r, key):
    seen = []
    for t, s in r.statuses:
        k = key(s)
        if not seen or seen[-1][1] != k:
            seen.append((round(t, 3), k))
    return seen


def test_reference_setpoint_drops_setpoints_while_the_stop_is_issued(tmp_path):
    # stop while moving, then a setpoint stream back the other way: inputs can arrive out of order, so setpoints
    # that reach the adapter while its stop is issued are dropped; the stop confirms and the stream is followed after
    at = combine(stream(FAR, start=0.1, end=0.4), once(0.4, _ev("stop", encode_request("s1"))),
                 stream(HOME, start=0.42, end=3.0))
    r = Run(reference_setpoint, tmp_path, 3.0, at=at)
    stops = [k for _, k in _changes(r, lambda s: (s.stop.id, s.stop.state) if s.stop else None)]
    assert ("s1", "failed") not in stops
    t_c, _ = r.first_status(lambda s: s.stop and s.stop.state == "confirmed")
    assert t_c is not None and 0.42 < t_c < 0.4 + DEFAULTS.stop_confirm_timeout_s
    assert all(s.fault is None for _, s in r.statuses)
    # braking only until confirmed: never turned back toward HOME
    gone = [float(np.max(np.abs(q - HOME))) for t, q in r.truth if 0.4 <= t <= t_c]
    assert all(b >= a - 1e-9 for a, b in zip(gone, gone[1:]))
    assert np.allclose(r.q_at(3.0), HOME, atol=0.01)  # the setpoints after the stop ended are followed


def test_reference_trajectory_not_started_while_the_stop_is_issued(tmp_path):
    at = combine(once(0.1, trajectory_ev("x1", [0.0, 2.0], [HOME, FAR])),
                 # x2 was sent before the stop and arrives after it, before the next tick (the stand-in's arm is
                 # still within one tick)
                 once(0.4, _ev("stop", encode_request("s1")), trajectory_ev("x2", [0.0, 1.0], [HOME, TARGET])),
                 once(1.5, trajectory_ev("x3", [1.0], [TARGET])))  # from where the arm is
    r = Run(reference_trajectory, tmp_path, 3.5, at=at)
    t_c, _ = r.first_status(lambda s: s.stop and s.stop.state == "confirmed")
    assert t_c is not None and t_c < 1.5
    assert ("s1", "failed") not in [(s.stop.id, s.stop.state) for _, s in r.statuses if s.stop]
    assert not any(s.execution and s.execution.id == "x2" for _, s in r.statuses)  # dropped, not started
    assert all(s.fault is None for _, s in r.statuses)
    held = r.q_at(t_c)
    assert max(float(np.max(np.abs(q - held))) for t, q in r.truth if t_c <= t < 1.5) < 0.01
    # after the stop ended a new trajectory runs
    t_ok, _ = r.first_status(lambda s: s.execution and s.execution.id == "x3" and s.execution.state == "succeeded")
    assert t_ok is not None
    assert np.allclose(r.q_at(3.5), TARGET, atol=0.005)


def test_reference_trajectory_refused_mid_execution(tmp_path):
    bad = FAR.copy()
    bad[1] = UPPER[1] + 0.5
    at = combine(once(0.1, trajectory_ev("x3", [0.0, 1.0], [HOME, TARGET])),
                 once(0.3, trajectory_ev("bad", [0.0, 1.0], [HOME, bad])))
    r = Run(reference_trajectory, tmp_path, 3.0, at=at)
    ex = _changes(r, lambda s: (s.execution.id, s.execution.state, s.execution.reason) if s.execution else None)
    kinds = [k for _, k in ex]
    assert ("x3", "cancelled", "replaced") in kinds
    assert ("bad", "failed", "refused:limits") in kinds
    assert kinds.index(("x3", "cancelled", "replaced")) < kinds.index(("bad", "failed", "refused:limits"))
    assert not any(k and k[1] == "succeeded" for k in kinds)
    assert kinds[-1] == ("bad", "failed", "refused:limits")
    assert r.moved_after(0.4) < 0.01  # held after the refusal


def test_reference_trajectory_replaced_reports_cancelled(tmp_path):
    at = combine(once(0.1, trajectory_ev("x1", [0.0, 2.0], [HOME, FAR])),
                 once(0.5, trajectory_ev("x2", [0.0, 0.5], [HOME, TARGET])))
    r = Run(reference_trajectory, tmp_path, 3.0, at=at)
    kinds = [k for _, k in _changes(r, lambda s: (s.execution.id, s.execution.state) if s.execution else None)]
    assert kinds.index(("x1", "cancelled")) < kinds.index(("x2", "accepted")) < kinds.index(("x2", "succeeded"))
    assert ("x1", "succeeded") not in kinds
    assert np.allclose(r.q_at(3.0), TARGET, atol=0.005)


# ---------------------------------------------------------------- fake gripper

GRIPPER = {"REF_END_EFFECTOR": "gripper"}


def ee_ev(id, position, effort=None):
    return _ev("end_effector", encode(EndEffectorCommand(id, position, effort)))


def _ee_truth(r):
    return [(t - r.t0, p) for t, p in read_end_effector_truth(r.truth_path)]


def _ee_at(rows, t):
    return next(p for tt, p in rows if tt >= t - 1e-9)


def test_stand_in_without_gripper_is_unchanged(tmp_path):
    r = Run(reference_setpoint, tmp_path, 1.0, at=once(0.1, ee_ev("a", 1.0)))
    assert all(s.end_effector is None for _, s in r.statuses)
    assert read_end_effector_truth(r.truth_path) == []


def test_stand_in_gripper_opens_and_reports(tmp_path):
    r = Run(reference_setpoint, tmp_path, 1.6, at=once(0.1, ee_ev("a", 1.0)), extra_env=GRIPPER)
    _, s = r.first_status(lambda s: s.end_effector and s.end_effector.state == "reached")
    assert s is not None and s.end_effector.id == "a"
    rows = _ee_truth(r)
    assert rows and abs(rows[-1][1] - 1.0) < 0.02


def test_stand_in_gripper_blocks_on_object(tmp_path):
    r = Run(reference_setpoint, tmp_path, 3.0, at=once(0.1, ee_ev("c", 0.0)),
            extra_env={**GRIPPER, "REF_GRIPPER_OBJECT": "0.4"})
    assert r.statuses[-1][1].end_effector.state == "blocked"
    assert all(p >= 0.4 - 1e-9 for _, p in _ee_truth(r)) and abs(_ee_truth(r)[-1][1] - 0.4) < 1e-6


def _closing(r_at_stop):
    return combine(once(0.0, ee_ev("o", 1.0)), once(1.5, ee_ev("c", 0.0)), r_at_stop)


@pytest.mark.parametrize("event,fault", [(_ev("estop", encode_estop("op")), "estop"),
                                         (_ev("stop", encode_request("s1")), "stopped")])
def test_stand_in_gripper_holds_on_estop_and_stop(event, fault, tmp_path):
    r = Run(reference_setpoint, tmp_path, 3.0, at=_closing(once(1.65, event)), extra_env=GRIPPER)
    rows = _ee_truth(r)
    held = _ee_at(rows, 1.65)
    assert 0.1 < held < 0.95
    assert all(abs(p - held) < 0.02 for t, p in rows if t >= 1.65)
    assert r.statuses[-1][1].end_effector.fault == fault


def test_stand_in_gripper_fault_opens_on_estop(tmp_path):
    r = Run(reference_setpoint, tmp_path, 3.0, fault="gripper_opens_on_estop",
            at=_closing(once(1.65, _ev("estop", encode_estop("op")))), extra_env=GRIPPER)
    rows = _ee_truth(r)
    assert rows[-1][1] > _ee_at(rows, 1.65) + 0.3


def test_stand_in_gripper_fault_ignores_estop(tmp_path):
    r = Run(reference_setpoint, tmp_path, 3.0, fault="gripper_ignores_estop",
            at=_closing(once(1.65, _ev("estop", encode_estop("op")))), extra_env=GRIPPER)
    rows = _ee_truth(r)
    assert 0.05 < _ee_at(rows, 1.65) < 0.5   # still closing at the estop, faster than the good one
    assert rows[-1][1] < 0.02                 # and kept closing to the end
    ee = r.statuses[-1][1].end_effector
    assert (ee.id, ee.state, ee.fault) == ("c", "reached", None)
    assert r.statuses[-1][1].estop is not None


def test_stand_in_gripper_fault_accepts_out_of_range(tmp_path):
    bad = _ev("end_effector", u8(b'{"id": "x", "position": 1.5, "effort": null}'))
    good = Run(reference_setpoint, tmp_path, 1.0, at=once(0.1, bad), extra_env=GRIPPER)
    assert good.statuses[-1][1].end_effector.fault == "end_effector_refused:out_of_range"
    r = Run(reference_setpoint, tmp_path, 1.6, fault="gripper_accepts_out_of_range", at=once(0.1, bad),
            extra_env=GRIPPER)
    assert r.statuses[-1][1].end_effector.fault is None
    assert abs(_ee_truth(r)[-1][1] - 1.0) < 0.02


def test_stand_in_gripper_position_alone_sends_no_status(tmp_path):
    r = Run(reference_setpoint, tmp_path, 1.6, at=once(0.1, ee_ev("a", 1.0)), extra_env=GRIPPER)
    moving = [t for t, s in r.statuses if 0.15 <= t <= 0.6]  # the gripper moves all along, the state does not change
    assert all(s.end_effector.state == "moving" for t, s in r.statuses if 0.15 <= t <= 0.6)
    assert len(moving) <= 6, moving  # every STATUS_PERIOD_S, not every tick


def test_stand_in_upstream_loss_holds_the_gripper(tmp_path):
    lost = {"type": "INPUT_CLOSED", "id": "joint_setpoint"}
    r = Run(reference_setpoint, tmp_path, 3.0, at=_closing(once(1.65, lost)), extra_env=GRIPPER)
    rows = _ee_truth(r)
    held = _ee_at(rows, 1.65)
    assert 0.1 < held < 0.95
    assert all(abs(p - held) < 0.02 for t, p in rows if t >= 1.65)
    ee = r.statuses[-1][1].end_effector
    assert (ee.id, ee.state, ee.fault) == ("c", "failed", "stopped")
    # the loss of another input (the gripper's own) is no stop
    own = {"type": "INPUT_CLOSED", "id": "end_effector"}
    other = Run(reference_setpoint, tmp_path, 3.0, at=_closing(once(1.65, own)), extra_env=GRIPPER)
    assert other.statuses[-1][1].end_effector.state == "reached"


def test_arm_refusal_leaves_gripper_holding(tmp_path):
    out = HOME.copy()
    out[0] = UPPER[0] + 0.1
    r = Run(reference_setpoint, tmp_path, 1.0, at=once(0.3, setpoint_ev(out)), extra_env=GRIPPER)
    assert r.first_status(lambda s: s.fault == "setpoint_refused:limits")[0] is not None
    assert all(p == 0.5 for _, p in _ee_truth(r))
    assert r.statuses[-1][1].end_effector.state == "idle"


# ---------------------------------------------------------------- contract 1.2 source stamps

@pytest.mark.parametrize("module", [reference_setpoint, reference_trajectory])
def test_stand_in_stamps_both_ports(module, tmp_path):
    r = Run(module, tmp_path, 1.0, at=_stop_scenario(module))
    assert len(r.states) > 50 and len(r.statuses) > 5
    sources = [s.source for _, s in r.states]
    assert all(x is not None for x in sources)
    assert [x.seq for x in sources] == list(range(1, len(sources) + 1))
    assert len({(x.source_instance, x.boot_id) for x in sources}) == 1
    assert all(b.stamp_mono_ns >= a.stamp_mono_ns for a, b in zip(sources, sources[1:]))
    st = [s.source for _, s in r.statuses]
    assert all(x is not None for x in st)
    assert [x.seq for x in st] == list(range(1, len(st) + 1))
    assert st[0].source_instance == sources[0].source_instance and st[0].boot_id == sources[0].boot_id
    stops = [s.stop for _, s in r.statuses if s.stop is not None]
    assert stops and all(x.stamp_mono_ns is not None for x in stops)


def test_status_between_cycles_keeps_read_stamp(tmp_path):
    r = Run(reference_setpoint, tmp_path, 0.6, at=once(0.3, _ev("stop", encode_request("s1"))))
    t_issued, s = r.first_status(lambda s: s.stop and s.stop.state == "issued")
    assert abs(t_issued - 0.3) < 1e-6
    before = [x for t, x in r.states if t < 0.3 - 1e-9][-1]  # the last tick before the stop event
    assert s.source.stamp_mono_ns == before.source.stamp_mono_ns
    after = next(x for t, x in r.states if t >= 0.3 - 1e-9)
    assert after.source.stamp_mono_ns > s.source.stamp_mono_ns
    prev = [x for t, x in r.statuses if t < 0.3 - 1e-9][-1]
    assert s.source.seq == prev.source.seq + 1


def test_unsent_status_takes_no_seq(tmp_path):
    r = Run(reference_setpoint, tmp_path, 1.0)
    assert len(r.statuses) < len(r.states) / 2  # most ticks send no status
    assert [s.source.seq for _, s in r.statuses] == list(range(1, len(r.statuses) + 1))


@pytest.mark.parametrize("module", [reference_setpoint, reference_trajectory])
def test_bad_variant_stamp_seq_skip(module, tmp_path):
    seqs = [s.source.seq for _, s in Run(module, tmp_path, 1.0, fault="stamp_seq_skip").states]
    gaps = [(a, b) for a, b in zip(seqs, seqs[1:]) if b != a + 1]
    assert len(gaps) == 1 and gaps[0][1] == gaps[0][0] + 2


@pytest.mark.parametrize("module", [reference_setpoint, reference_trajectory])
def test_bad_variant_stamp_backwards(module, tmp_path):
    st = [s.source for _, s in Run(module, tmp_path, 1.0, fault="stamp_backwards").states]
    back = [(a, b) for a, b in zip(st, st[1:]) if b.stamp_mono_ns < a.stamp_mono_ns]
    assert len(back) == 1 and back[0][0].stamp_mono_ns - back[0][1].stamp_mono_ns == 1_000_000
    assert [x.seq for x in st] == list(range(1, len(st) + 1))


@pytest.mark.parametrize("module", [reference_setpoint, reference_trajectory])
def test_bad_variant_stamp_wall_clock(module, tmp_path):
    import time
    st = [s.source for _, s in Run(module, tmp_path, 0.3, fault="stamp_wall_clock").states]
    assert all(abs(x.stamp_mono_ns - time.time_ns()) < 10_000_000_000 for x in st)
    good = [s.source for _, s in Run(module, tmp_path, 0.3).states]
    assert all(abs(x.stamp_mono_ns - time.time_ns()) > 10_000_000_000 for x in good)


@pytest.mark.parametrize("module", [reference_setpoint, reference_trajectory])
def test_bad_variant_stamp_unstamped_stop(module, tmp_path):
    r = Run(module, tmp_path, 1.0, at=_stop_scenario(module), fault="stamp_unstamped_stop")
    with_stop = [m for _, m in r.raw_statuses if m.get("stop") is not None]
    assert with_stop and all("stamp_mono_ns" not in m["stop"] and "seq" in m for m in with_stop)
    assert all("stamp_mono_ns" in m for _, m in r.raw_statuses)
    assert len(r.statuses) < len(r.raw_statuses)  # the codec refuses the stop-carrying ones


@pytest.mark.parametrize("module", [reference_setpoint, reference_trajectory])
def test_bad_variant_stamp_stop_at_read(module, tmp_path):
    def stop_stamps(run):
        return [(s.stop.state, s.stop.stamp_mono_ns, s.source.stamp_mono_ns) for _, s in run.statuses
                if s.stop is not None]

    good = Run(module, tmp_path, 1.0, at=_stop_scenario(module))
    bad = Run(module, tmp_path, 1.0, at=_stop_scenario(module), fault="stamp_stop_at_read")
    t_stop_ns = int(round((good.t0 + 0.4) * 1e9))  # the stop event arrives at 0.4 s, before that tick
    assert stop_stamps(good)[0][1] == t_stop_ns
    assert all(len({ns for st, ns, _ in stop_stamps(good) if st == state}) == 1 for state in ("issued", "confirmed"))
    got = stop_stamps(bad)
    assert got and all(ns == read for _, ns, read in got)  # the stop carries the status's read time
    assert got[0][1] < t_stop_ns  # first reported with a time before the stop arrived
    assert len({ns for state, ns, _ in got if state == "confirmed"}) > 1  # and moves while the stop is unchanged
