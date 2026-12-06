"""Trajectory executor (A2): names, timing, measured arrival, nothing sent at startup. Fake clock, no dora."""

import copy
import dataclasses
from pathlib import Path
from dora_moveit.conformance import REF_ARM_PACKAGE

import numpy as np
import pytest
import yaml

from dora_moveit.controller.messages import (
    ArmStatus,
    ChainState,
    EstopState,
    ExecState,
    JointState,
    Setpoint,
    Trajectory,
)
from dora_moveit.description.arm import parse_arm_description
from dora_moveit.trajectory_execution.trajectory_executor import ExecutorConfig, TrajectoryExecutor

REF = REF_ARM_PACKAGE / "arms" / "ref_arm.arm.yaml"
DT = 0.02

Q0 = np.array([0.3, -0.4, 0.6, 0.0])   # ref arm "home"
Q1 = np.array([0.0, 0.5, -0.5, 1.0])   # ref arm "ready"
N = 4
J2_LOWER = -1.5


def _ref_data():
    return yaml.safe_load(REF.read_text())


def make(desc, **over):
    cfg = dataclasses.replace(ExecutorConfig.from_env({}), **over)
    return TrajectoryExecutor.from_description(desc, cfg)


def flat(waypoints):
    return np.concatenate([np.asarray(w, dtype=np.float32) for w in waypoints])


def state(ex, q, names_reversed=False):
    chains, i = {}, 0
    for cname, names in ex.spec.items():
        vals = [float(v) for v in q[i:i + len(names)]]
        i += len(names)
        pairs = list(zip(names, vals))
        if names_reversed:
            pairs.reverse()
        chains[cname] = ChainState(tuple(n for n, _ in pairs), tuple(v for _, v in pairs), None)
    return JointState(0.0, chains)


def run_until(ex, t_end, measured=None, start=None):
    """Tick every DT up to t_end; feed ``measured(t)`` (None: no feedback). Returns [(t, port, msg)]."""
    t = getattr(ex, "_test_t", 0.0) if start is None else start
    out = []
    while t <= t_end + 1e-9:
        if measured is not None:
            q = measured(t)
            if q is not None:
                ex.on_state(state(ex, q), t)
        out += [(t, p, m) for p, m in ex.tick(t)]
        t = round(t + DT, 6)
    ex._test_t = t
    return out


def sent(out, port):
    return [(t, m) for t, p, m in out if p == port]


@pytest.fixture
def desc():
    return parse_arm_description(_ref_data())


@pytest.fixture
def ex(desc):
    return make(desc)


@pytest.fixture
def ex_with_state(desc):
    e = make(desc)
    e.on_state(state(e, Q0), 0.0)
    return e


@pytest.fixture
def ex_at_hard_stop(desc):
    e = make(desc)
    q = Q0.copy()
    q[1] = J2_LOWER - 0.022
    e.on_state(state(e, q), 0.0)
    e._test_q = q
    return e


@pytest.fixture
def ex_traj(desc):
    e = make(desc, mode="trajectory", timing="exact")
    e.on_state(state(e, Q0), 0.0)
    return e


@pytest.fixture
def ex_dual():
    data = copy.deepcopy(_ref_data())
    main = data["chains"].pop("main")
    left, right = copy.deepcopy(main), copy.deepcopy(main)
    left["mount"] = {"parent": "world", "xyz": [0, 0.3, 0], "rpy": [0, 0, 0]}
    right["mount"] = {"parent": "world", "xyz": [0, -0.3, 0], "rpy": [0, 0, 0]}
    for i, j in enumerate(right["joints"]):
        right["joints"][i] = dict(j, name="r_" + j["name"])
    data["chains"] = {"left": left, "right": right}
    return make(parse_arm_description(data))


# ---------------------------------------------------------------- startup


def test_sends_nothing_at_startup(ex):
    ports = [p for p, _ in ex.tick(0.0)] + [p for p, _ in ex.tick(0.02)]
    assert "setpoint_out" not in ports and "trajectory_out" not in ports
    ex.on_state(state(ex, Q0), 0.03)
    ports = [p for p, _ in ex.tick(0.04)]
    assert ports == ["execution_status"]
    assert ex.status()["state"] == "idle" and ex.plan_duration == 0.0


# ---------------------------------------------------------------- arrival


def test_completes_only_after_measured_arrival(ex_with_state):
    ex = ex_with_state            # measured stays at Q0
    ex.on_trajectory(flat([Q0, Q1]), 2, N, 0.0)
    assert ex.plan_duration > 0.5
    run_until(ex, ex.plan_duration + 0.5, measured=lambda t: Q0)   # the arm did not move
    assert ex.status()["state"] == "running"
    run_until(ex, ex.plan_duration + 2.1, measured=lambda t: Q0)
    st = ex.status()
    assert st["state"] == "failed" and st["reason"].startswith("not_arrived")
    assert st["reason"].startswith("not_arrived:main.j3=")       # j3 is the farthest joint (1.1 rad)
    assert st["success"] is False and st["is_executing"] is False


def test_succeeds_when_measured_reaches_goal(ex_with_state):
    ex = ex_with_state
    ex.on_trajectory(flat([Q0, Q1]), 2, N, 0.0)
    assert ex.status()["state"] == "accepted"
    d = ex.plan_duration
    # the arm reaches the goal at the end of the plan, within tolerance
    near = Q1 + np.array([0.01, -0.01, 0.005, 0.0])
    out = run_until(ex, d + 0.1, measured=lambda t: near if t >= d else Q0)
    assert ex.status()["state"] == "running"        # within tolerance, but not yet settled
    sps = sent(out, "setpoint_out")
    assert sps and all(isinstance(m, Setpoint) for _, m in sps)
    assert np.allclose(sps[-1][1].chains["main"].position, Q1, atol=1e-6)  # keeps sending the goal
    run_until(ex, d + 0.3, measured=lambda t: near)
    st = ex.status()
    assert st["state"] == "succeeded" and st["success"] is True and st["progress"] == 1.0


def test_setpoints_follow_timed_path_and_expire(ex_with_state):
    ex = ex_with_state
    ex.on_trajectory(flat([Q0, Q1]), 2, N, 0.0)
    out = run_until(ex, ex.plan_duration, measured=lambda t: Q0)
    sps = [m for _, m in sent(out, "setpoint_out")]
    assert [m.seq for m in sps] == list(range(sps[0].seq, sps[0].seq + len(sps)))
    assert all(m.expires_in == pytest.approx(0.1) for m in sps)
    assert sps[0].chains["main"].names == ("j1", "j2", "j3", "j4")
    assert np.allclose(sps[0].chains["main"].position, Q0)        # starts at the measured position
    steps = np.diff([m.chains["main"].position for m in sps], axis=0)
    assert np.all(np.abs(steps) <= 0.5 * np.array([2.0, 1.5, 2.5, 3.0]) * DT + 1e-6)  # within scaled speed


def test_zero_length_goal_succeeds(ex_with_state):
    ex = ex_with_state
    ex.on_trajectory(flat([Q0, Q0, Q0]), 3, N, 0.0)
    assert ex.plan_duration < 0.01      # float32 waypoints vs the float64 measured start: a tiny path at most
    run_until(ex, 0.3, measured=lambda t: Q0)
    st = ex.status()
    assert st["state"] == "succeeded" and st["progress"] == 1.0


# ---------------------------------------------------------------- start and limits


def test_start_slightly_outside_limits_is_clamped(ex_at_hard_stop):
    ex = ex_at_hard_stop          # measured j2 = lower - 0.022 (arm resting on its hard stop)
    q = ex._test_q
    ex.on_trajectory(flat([q, Q1]), 2, N, 0.0)
    assert ex.status()["state"] == "accepted"
    out = run_until(ex, 0.1, measured=lambda t: q)
    assert ex.status()["state"] == "running"
    first = sent(out, "setpoint_out")[0][1].chains["main"].position
    assert first[1] == pytest.approx(J2_LOWER)
    for _, m in sent(out, "setpoint_out"):
        assert m.chains["main"].position[1] >= J2_LOWER - 1e-9


def test_start_far_outside_limits_fails_without_output(ex_with_state):
    ex = ex_with_state
    q = Q0.copy()
    q[1] = J2_LOWER - 0.2
    ex.on_state(state(ex, q), 0.0)
    ex.on_trajectory(flat([q, Q1]), 2, N, 0.0)
    st = ex.status()
    assert st["state"] == "failed" and st["reason"] == "start_out_of_limits:main.j2"
    out = run_until(ex, 0.5, measured=lambda t: q)
    assert not sent(out, "setpoint_out") and not sent(out, "trajectory_out")


def test_waypoint_out_of_limits_fails(ex_with_state):
    ex = ex_with_state
    bad = Q1.copy()
    bad[2] = 1.2 + 0.06           # j3 upper is 1.2; further out than start_limit_tolerance (0.05)
    ex.on_trajectory(flat([Q0, bad, Q1]), 3, N, 0.0)
    assert ex.status()["state"] == "failed" and ex.status()["reason"] == "waypoint_out_of_limits"
    out = run_until(ex, 0.2, measured=lambda t: Q0)
    assert not sent(out, "setpoint_out")


def test_waypoint_slightly_outside_limits_fails_when_start_is_inside(ex_with_state):
    ex = ex_with_state            # measured start inside every limit: waypoints get no tolerance
    near = Q1.copy()
    near[2] = 1.2 + 0.01          # j3 upper is 1.2
    ex.on_trajectory(flat([Q0, near, Q1]), 3, N, 0.0)
    assert ex.status()["state"] == "failed" and ex.status()["reason"] == "waypoint_out_of_limits"
    assert not sent(run_until(ex, 0.2, measured=lambda t: Q0), "setpoint_out")


def _hard_stop_desc():
    """The ref arm with j2's lower limit at 0, like an arm whose rest pose is its hard stop at 0."""
    data = _ref_data()
    main = data["chains"]["main"]
    main["joints"][1]["lower"] = 0.0
    main["named_poses"]["home"] = [0.3, 0.2, 0.6, 0.0]
    return parse_arm_description(data)


def _simulated_arm_run(ex, q, t_end):
    """A simulated arm that is at the last setpoint one tick later. Returns every sent setpoint position."""
    q, positions, t = np.array(q, dtype=float), [], 0.0
    while t <= t_end + 1e-9:
        ex.on_state(state(ex, q), t)
        for port, msg in ex.tick(t):
            if port == "setpoint_out":
                q = np.array(msg.chains["main"].position, dtype=float)
                positions.append(q)
        t = round(t + DT, 6)
    return positions


def test_planned_from_hard_stop_reading_is_clamped_and_succeeds():
    from dora_moveit.motion_planner.planner_simple_op import plan_linear

    desc = _hard_stop_desc()
    ex = make(desc)
    start = np.array([0.3, -0.022, 0.6, 0.0])     # resting 0.022 below j2's lower limit 0
    goal = np.array([0.3, 0.5, 0.6, 0.0])
    wps = plan_linear(start, goal)                 # the planner interpolates from the measured start
    assert sum(1 for w in wps if w[1] < 0.0) >= 3  # its first few waypoints are below the limit too
    ex.on_state(state(ex, start), 0.0)
    ex.on_trajectory(flat(wps), len(wps), N, 0.0)
    assert ex.status()["state"] == "accepted", ex.status()["reason"]
    positions = _simulated_arm_run(ex, start, ex.plan_duration + 1.0)
    assert positions
    lo, hi = ex.lower, ex.upper
    assert lo[1] == 0.0
    for p in positions:
        assert np.all(p >= lo - 1e-9) and np.all(p <= hi + 1e-9)
    assert ex.status()["state"] == "succeeded"


@pytest.mark.parametrize("joint, value", [
    (1, 2.0 + 0.01),     # the same joint, past the other (upper) limit
    (2, -2.2 - 0.01),    # another joint, past its lower limit
])
def test_hard_stop_tolerance_only_for_that_joint_and_side(joint, value):
    desc = _hard_stop_desc()
    ex = make(desc)
    start = np.array([0.3, -0.022, 0.6, 0.0])     # j2 resting 0.022 below its lower limit 0
    bad = np.array([0.3, 0.5, 0.6, 0.0])
    bad[joint] = value
    ex.on_state(state(ex, start), 0.0)
    ex.on_trajectory(flat([start, np.array([0.3, -0.01, 0.6, 0.0]), bad]), 3, N, 0.0)
    assert ex.status()["state"] == "failed" and ex.status()["reason"] == "waypoint_out_of_limits"
    assert not _simulated_arm_run(ex, start, 0.3)


def test_planned_waypoint_too_far_below_limit_fails():
    desc = _hard_stop_desc()
    ex = make(desc)
    start = np.array([0.3, -0.022, 0.6, 0.0])
    far = np.array([0.3, -0.06, 0.6, 0.0])          # 0.06 below the limit: more than start_limit_tolerance
    ex.on_state(state(ex, start), 0.0)
    ex.on_trajectory(flat([start, far, np.array([0.3, 0.5, 0.6, 0.0])]), 3, N, 0.0)
    assert ex.status()["state"] == "failed" and ex.status()["reason"] == "waypoint_out_of_limits"
    assert not _simulated_arm_run(ex, start, 0.3)


def test_no_feedback_before_trajectory_fails(ex):
    ex.on_trajectory(flat([Q0, Q1]), 2, N, 0.0)
    assert ex.status()["state"] == "failed" and ex.status()["reason"] == "no_feedback"
    assert not sent(run_until(ex, 0.2), "setpoint_out")


def test_wrong_joint_count_fails(ex_with_state):
    ex = ex_with_state
    ex.on_trajectory(flat([Q0[:3], Q1[:3]]), 2, 3, 0.0)
    assert ex.status()["state"] == "failed" and ex.status()["reason"].startswith("bad_trajectory")


def test_state_with_unknown_joint_is_ignored(ex):
    js = state(ex, Q0)
    bad = JointState(0.0, {"main": ChainState(("j1", "j2", "j3", "jX"), tuple(Q0), None)})
    ex.on_state(bad, 0.0)
    ex.on_trajectory(flat([Q0, Q1]), 2, N, 0.0)
    assert ex.status()["reason"] == "no_feedback"
    ex.on_state(js, 0.0)
    ex.on_trajectory(flat([Q0, Q1]), 2, N, 0.0)
    assert ex.status()["state"] == "accepted"


def test_repeated_identical_trajectory_ignored_while_running(ex_with_state):
    ex = ex_with_state
    traj = flat([Q0, Q1])
    ex.on_trajectory(traj, 2, N, 0.0)
    run_until(ex, 0.2, measured=lambda t: Q0)
    first = ex.status()["id"]
    ex.on_trajectory(traj.copy(), 2, N, 0.2)
    assert ex.status()["id"] == first and ex.status()["state"] == "running"
    assert ex.status()["execution_count"] == 1


# ---------------------------------------------------------------- losing the arm


def test_feedback_loss_fails_and_stops_streaming(ex_with_state):
    ex = ex_with_state
    ex.on_trajectory(flat([Q0, Q1]), 2, N, 0.0)
    out = run_until(ex, 1.5, measured=lambda t: Q0 if t <= 0.3 else None)   # feedback ends at 0.3 s
    st = ex.status()
    assert st["state"] == "failed" and st["reason"] == "no_feedback"
    failed_at = min(t for t, p, m in out if p == "execution_status" and m["state"] == "failed")
    assert failed_at <= 0.3 + 0.5 + DT + 1e-9
    assert all(t < failed_at for t, _ in sent(out, "setpoint_out"))


def test_halt_marks_stopped_and_stops_streaming(ex_with_state):
    ex = ex_with_state
    ex.on_trajectory(flat([Q0, Q1]), 2, N, 0.0)
    out = run_until(ex, 0.2, measured=lambda t: Q0)
    assert sent(out, "setpoint_out")
    ex.on_halt("stop:mg-3", 0.21)
    st = ex.status()
    assert st["state"] == "stopped" and st["reason"] == "stop:mg-3" and st["success"] is False
    out = run_until(ex, ex.plan_duration + 3.0, measured=lambda t: Q0)
    assert not sent(out, "setpoint_out")
    assert ex.status()["state"] == "stopped"


def _status(estop=None, execution=None):
    return ArmStatus(0.0, "1.0", "setpoint", None, True, estop, None, None, execution, None)


def test_estop_status_fails_execution(ex_with_state):
    ex = ex_with_state
    ex.on_trajectory(flat([Q0, Q1]), 2, N, 0.0)
    run_until(ex, 0.2, measured=lambda t: Q0)
    ex.on_arm_status(_status(), 0.21)
    assert ex.status()["state"] == "running"
    ex.on_arm_status(_status(EstopState("operator", "issued")), 0.22)
    st = ex.status()
    assert st["state"] == "failed" and st["reason"] == "estop:operator"
    assert not sent(run_until(ex, 1.0, measured=lambda t: Q0), "setpoint_out")


# ---------------------------------------------------------------- trajectory mode


def test_trajectory_mode_sends_once_with_tolerances(ex_traj):
    ex = ex_traj
    ex.on_trajectory(flat([Q0, Q1]), 2, N, 0.0)
    d = ex.plan_duration
    out = run_until(ex, d + 0.1, measured=lambda t: Q0)
    assert not sent(out, "setpoint_out")
    trajs = sent(out, "trajectory_out")
    assert len(trajs) == 1
    tr = trajs[0][1]
    assert isinstance(tr, Trajectory)
    assert tr.id == ex.status()["id"] and tr.timing == "exact"
    assert tr.goal_tolerance == pytest.approx(0.02) and tr.goal_time_tolerance == pytest.approx(2.0)
    assert tr.chains == {"main": ("j1", "j2", "j3", "j4")}
    ts = [p.t for p in tr.points]
    assert ts[0] == 0.0 and ts[-1] == pytest.approx(d)
    assert np.allclose(np.diff(ts)[:-1], 0.05)
    assert np.allclose(tr.points[0].chains["main"], Q0) and np.allclose(tr.points[-1].chains["main"], Q1)

    # the controller's "succeeded" alone is not arrival: the executor checks the measured position
    ex.on_arm_status(_status(execution=ExecState(tr.id, "succeeded", "")), d + 0.11)
    run_until(ex, d + 1.0, measured=lambda t: Q0)
    assert ex.status()["state"] == "running"
    run_until(ex, d + 1.5, measured=lambda t: Q1)
    assert ex.status()["state"] == "succeeded"


def test_trajectory_mode_controller_timing_sends_waypoints(desc):
    ex = make(desc, mode="trajectory", timing="controller")
    ex.on_state(state(ex, Q0), 0.0)
    mid = (Q0 + Q1) / 2 + np.array([0.0, 0.2, 0.0, 0.0])
    ex.on_trajectory(flat([Q0, mid, Q1]), 3, N, 0.0)
    tr = sent(run_until(ex, 0.1, measured=lambda t: Q0), "trajectory_out")[0][1]
    assert tr.timing == "controller" and len(tr.points) == 3
    assert np.allclose(tr.points[1].chains["main"], mid, atol=1e-6)
    assert tr.points[0].t == 0.0 and tr.points[-1].t == pytest.approx(ex.plan_duration)


def test_trajectory_mode_follows_controller_failure(ex_traj):
    ex = ex_traj
    ex.on_trajectory(flat([Q0, Q1]), 2, N, 0.0)
    run_until(ex, 0.1, measured=lambda t: Q0)
    eid = ex.status()["id"]
    ex.on_arm_status(_status(execution=ExecState("other", "failed", "x")), 0.11)
    assert ex.status()["state"] == "running"
    ex.on_arm_status(_status(execution=ExecState(eid, "failed", "tracking")), 0.12)
    assert ex.status()["state"] == "failed" and "tracking" in ex.status()["reason"]


# ---------------------------------------------------------------- two chains


def test_dual_chain_flat_trajectory_split_by_chain(ex_dual):
    ex = ex_dual
    L0, L1 = Q0, Q1
    R0, R1 = Q1, Q0
    start, goal = np.concatenate([L0, R0]), np.concatenate([L1, R1])
    ex.on_state(state(ex, start, names_reversed=True), 0.0)   # joint order differs from the description
    ex.on_trajectory(flat([start, goal]), 2, 2 * N, 0.0)
    d = ex.plan_duration
    out = run_until(ex, d + 0.05, measured=lambda t: start)
    sps = [m for _, m in sent(out, "setpoint_out")]
    assert set(sps[0].chains) == {"left", "right"}
    assert sps[0].chains["right"].names == ("r_j1", "r_j2", "r_j3", "r_j4")
    assert np.allclose(sps[0].chains["left"].position, L0) and np.allclose(sps[0].chains["right"].position, R0)
    assert np.allclose(sps[-1].chains["left"].position, L1) and np.allclose(sps[-1].chains["right"].position, R1)
    run_until(ex, d + 0.5, measured=lambda t: goal)
    assert ex.status()["state"] == "succeeded"


# ---------------------------------------------------------------- status and config


def test_legacy_status_fields_present(ex_with_state):
    ex = ex_with_state
    ex.on_trajectory(flat([Q0, Q1]), 2, N, 0.0)
    out = run_until(ex, ex.plan_duration / 2, measured=lambda t: Q0)
    st = sent(out, "execution_status")[-1][1]
    for key in ("is_executing", "execution_count", "current_waypoint", "total_waypoints", "progress",
                "id", "state", "reason", "success"):
        assert key in st, key
    assert st["is_executing"] is True and st["execution_count"] == 1 and st["id"] == "exec-1"
    assert st["state"] == "running" and st["success"] is False and st["total_waypoints"] == 2
    assert 0.3 < st["progress"] < 0.7
    assert st == ex.status()


def test_config_from_env_defaults_and_values():
    cfg = ExecutorConfig.from_env({})
    assert (cfg.mode, cfg.timing) == ("setpoint", "exact")
    assert (cfg.velocity_scale, cfg.accel_scale) == (0.5, 0.5)
    assert (cfg.arrival_tolerance, cfg.arrival_timeout_s, cfg.setpoint_expiry_s, cfg.start_limit_tolerance) == (
        0.02, 2.0, 0.1, 0.05)
    assert cfg.arrival_settle_s == 0.2 and cfg.feedback_timeout_s == 0.5 and cfg.sample_dt == 0.05
    cfg = ExecutorConfig.from_env({"ARM_CONTROLLER_MODE": "trajectory", "ARM_CONTROLLER_TIMING": "controller",
                                   "EXEC_VELOCITY_SCALE": "0.25", "ARRIVAL_TOLERANCE": "0.04"})
    assert (cfg.mode, cfg.timing, cfg.velocity_scale, cfg.arrival_tolerance) == (
        "trajectory", "controller", 0.25, 0.04)
    with pytest.raises(ValueError):
        ExecutorConfig.from_env({"ARM_CONTROLLER_MODE": "joint_commands"})


def test_config_setpoint_expiry_bounded():
    assert ExecutorConfig.from_env({"SETPOINT_EXPIRY_S": "1.0"}).setpoint_expiry_s == 1.0
    for bad in ("100", "1.5", "0", "-0.1", "inf", "nan"):
        with pytest.raises(ValueError, match="setpoint_expiry_s"):
            ExecutorConfig.from_env({"SETPOINT_EXPIRY_S": bad})


def test_interp_speed_env_warns(capsys):
    ExecutorConfig.from_env({"EXEC_INTERP_SPEED": "0.3"})
    text = capsys.readouterr()
    assert "EXEC_INTERP_SPEED" in text.out + text.err and "A2" in text.out + text.err
    ExecutorConfig.from_env({})
    text = capsys.readouterr()
    assert "EXEC_INTERP_SPEED" not in text.out + text.err


# ---------------------------------------------------------------- dora node glue


class _FakeNode:
    def __init__(self):
        self.sent = []

    def send_output(self, port, value):
        self.sent.append((port, value))


def test_node_loop_decodes_inputs_and_sends_by_name(desc):
    import pyarrow as pa

    from dora_moveit.controller.messages import decode_setpoint, encode
    from dora_moveit.trajectory_execution import trajectory_executor as te

    ex = make(desc)
    node = _FakeNode()
    clock = iter([0.0, 0.0, 0.02, 0.04, 0.05, 0.06])
    events = [
        {"type": "INPUT", "id": "arm_joint_state", "value": encode(state(ex, Q0))},
        {"type": "INPUT", "id": "trajectory", "value": pa.array(flat([Q0, Q1]), type=pa.float32()),
         "metadata": {"num_waypoints": 2, "num_joints": N}},
        {"type": "INPUT", "id": "tick", "value": None},
        {"type": "INPUT", "id": "tick", "value": None},
        {"type": "INPUT", "id": "halt", "value": pa.array(list(b"not json"), type=pa.uint8())},
        {"type": "INPUT", "id": "tick", "value": None},
        {"type": "STOP"},
    ]
    te.run(node, ex, events=events, clock=lambda: next(clock))
    ports = [p for p, _ in node.sent]
    assert ports == ["setpoint_out", "execution_status", "setpoint_out", "execution_status", "execution_status"]
    sp = decode_setpoint(node.sent[0][1])
    assert sp.chains["main"].names == ("j1", "j2", "j3", "j4") and sp.expires_in == pytest.approx(0.1)
    import json
    last = json.loads(bytes(node.sent[-1][1].to_pylist()).decode())
    assert last["state"] == "stopped" and last["reason"] == "halt"     # a malformed halt still halts


def test_main_requires_description(monkeypatch):
    from dora_moveit.trajectory_execution import trajectory_executor as te

    monkeypatch.delenv("ROBOT_DESCRIPTION", raising=False)
    monkeypatch.setenv("ROBOT_CONFIG_MODULE", "my_arm_config")
    with pytest.raises(SystemExit) as info:
        te.main()
    assert "ROBOT_DESCRIPTION" in str(info.value) and "ARM_CONTROLLER_CONTRACT" in str(info.value)


# ---------------------------------------------------------------- plan ids and cancellation


def _halt_event(payload):
    import json

    import pyarrow as pa
    raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    return {"type": "INPUT", "id": "halt", "value": pa.array(list(raw), type=pa.uint8())}


def _traj_event(wps, **meta):
    import pyarrow as pa
    return {"type": "INPUT", "id": "trajectory", "value": pa.array(flat(wps), type=pa.float32()),
            "metadata": {"num_waypoints": len(wps), "num_joints": N, **meta}}


def _accepted(ex, rid, now=0.4):
    before = ex.status()["execution_count"]
    ex.on_trajectory(flat([Q0, Q1]), 2, N, now, request_id=rid)
    return ex.status()["execution_count"] > before


def test_plan_only_trajectory_is_ignored(ex_with_state):
    ex = ex_with_state
    before = ex.status()
    ex.on_trajectory(flat([Q0, Q1]), 2, N, 0.1, execute=False)
    assert ex.status() == before
    ports = [p for p, _ in ex.tick(0.2)]
    assert ports == ["execution_status"]


def test_cancelled_request_never_runs(ex_with_state):
    ex = ex_with_state
    ex.on_halt("stop:s", 0.3, cancel_through=10)
    assert not _accepted(ex, 10)
    assert ex.status()["state"] == "idle"
    assert _accepted(ex, 11)


def test_cancel_watermark_only_grows(ex_with_state):
    ex = ex_with_state
    ex.on_halt("stop:s", 0.3, cancel_through=10)
    ex.on_halt("stop:s", 0.3, cancel_through=5)
    assert not _accepted(ex, 7)


def test_trajectory_without_id_runs_as_before(ex_with_state):
    ex = ex_with_state
    ex.on_halt("stop:s", 0.3, cancel_through=10)
    ex.on_trajectory(flat([Q0, Q1]), 2, N, 0.4)
    assert ex.status()["state"] == "accepted"


def test_handle_event_reads_ids_from_metadata(ex_with_state):
    from dora_moveit.trajectory_execution.trajectory_executor import handle_event
    ex = ex_with_state
    handle_event(None, ex, _halt_event({"reason": "stop:s", "cancel_through": 3}), 0.3)
    handle_event(None, ex, _traj_event([Q0, Q1], request_id=3), 0.4)
    assert ex.status()["state"] == "idle"
    handle_event(None, ex, _traj_event([Q0, Q1], request_id=4, execute=False), 0.4)
    assert ex.status()["state"] == "idle"
    handle_event(None, ex, _traj_event([Q0, Q1], request_id=4), 0.4)
    assert ex.status()["state"] == "accepted"


@pytest.mark.parametrize("payload", [{"reason": "x"}, b"not json", {"reason": "x", "cancel_through": -2},
                                     {"reason": "x", "cancel_through": True}])
def test_halt_without_cancel_through_still_halts(ex_with_state, payload):
    from dora_moveit.trajectory_execution.trajectory_executor import handle_event
    ex = ex_with_state
    ex.on_trajectory(flat([Q0, Q1]), 2, N, 0.0)
    assert ex.status()["is_executing"]
    handle_event(None, ex, _halt_event(payload), 0.1)
    assert ex.status()["state"] == "stopped"
    assert _accepted(ex, 0)


def test_status_reports_the_request_id_of_the_accepted_trajectory(ex_with_state):
    ex = ex_with_state
    assert ex.status()["request_id"] is None  # nothing accepted yet
    ex.on_trajectory(flat([Q0, Q1]), 2, N, 0.1, request_id=7)
    assert ex.status()["request_id"] == 7
    ex.on_halt("stop:s", 0.2, cancel_through=8)
    ex.on_trajectory(flat([Q1, Q0]), 2, N, 0.3, request_id=8)  # cancelled: changes nothing
    assert ex.status()["request_id"] == 7 and ex.status()["execution_count"] == 1
    ex.on_trajectory(flat([Q1, Q0]), 2, N, 0.3, request_id=9, execute=False)  # plan only: changes nothing
    assert ex.status()["request_id"] == 7
    ex.on_trajectory(flat([Q0, Q1]), 2, N, 0.4)  # no id
    assert ex.status()["request_id"] is None and ex.status()["execution_count"] == 2
    assert [m for p, m in ex.tick(0.42) if p == "execution_status"][0]["request_id"] is None
