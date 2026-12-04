"""dora-mujoco as a setpoint adapter of the arm controller contract 1.0 (no dora: the node's parts are driven here)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from dora_moveit.controller.messages import (
    ChainTarget,
    Setpoint,
    decode_state,
    decode_status,
    encode,
    encode_estop,
    encode_request,
)
from dora_moveit.description.arm import load_arm_description
from dora_mujoco.arm_adapter import (
    JointMap,
    MujocoArmAdapter,
    contract_node_from_env,
    fit_damping,
    make_core,
    set_initial_pose,
)
from dora_mujoco.main import MuJoCoSimulator

REPO = Path(__file__).resolve().parents[2]
GEN72_XML = REPO / "examples/move_group_demo/models/GEN72_base.xml"
GEN72_DESC = REPO / "examples/move_group_demo/move_group_demo/config/gen72.arm.yaml"
LM3_XML = REPO / "examples/lebai_lm3/models/lm3.xml"
LM3_DESC = REPO / "examples/lebai_lm3/lebai_demo/config/lm3.arm.yaml"
LM3_MAP = Path(__file__).parent / "lm3.sim_joints.yaml"

GEN72_NAMES = tuple(f"joint{i}" for i in range(1, 8))
DT = 0.01  # the contract dataflows' tick


class Rig:
    """A simulator, its joint map and the adapter, ticked on a fake clock."""

    def __init__(self, xml: Path, desc: Path, map_path=None, pose=None):
        self.sim = MuJoCoSimulator(str(xml))
        self.desc = load_arm_description(desc)
        self.jmap = JointMap.load(self.sim.model, self.desc, map_path)
        fit_damping(self.sim.model, self.jmap, self.desc)
        if pose is not None:
            set_initial_pose(self.sim.model, self.sim.data, self.jmap, self.desc, pose)
        self.t = 100.0
        self.core = make_core(self.desc)
        self.adapter = MujocoArmAdapter(self.sim, self.jmap, self.core, wall=lambda: self.t + 1e6, desc=self.desc)
        self.names = tuple(j.name for j in self.desc.chains[0].joints)

    def tick(self, n: int = 1):
        js = None
        for _ in range(n):
            self.t += DT
            js = self.adapter.tick(self.t)
        return js

    def q(self) -> np.ndarray:
        return self.sim.data.qpos[self.jmap.qpos_index["main"]].copy()

    def setpoint(self, q, expires_in=0.1, seq=0):
        sp = Setpoint(seq, expires_in, {"main": ChainTarget(self.names, tuple(float(x) for x in q))})
        self.core.on_setpoint(sp, self.t)

    def stream(self, q_from, q_to, seconds, then_hold=0.0, until=1.0):
        """Setpoints every tick along a smooth ramp (cut at the fraction ``until`` of its time), then the end
        point for ``then_hold`` seconds."""
        n = int(round(seconds / DT))
        for k in range(1, int(round(n * until)) + 1):
            s = k / n
            s = s * s * (3 - 2 * s)
            self.setpoint(q_from + (q_to - q_from) * s)
            self.tick()
        for _ in range(int(round(then_hold / DT))):
            self.setpoint(q_to)
            self.tick()

    def status(self):
        return self.adapter.status(self.t)


@pytest.fixture(autouse=True)
def _no_model_env(monkeypatch):
    monkeypatch.delenv("MODEL_NAME", raising=False)


@pytest.fixture
def gen72():
    return Rig(GEN72_XML, GEN72_DESC)


@pytest.fixture
def lm3():
    return Rig(LM3_XML, LM3_DESC, LM3_MAP)


# ---------------------------------------------------------------- joint map

def test_joint_map_same_names(gen72):
    m = gen72.sim.model
    import mujoco

    for i, name in enumerate(GEN72_NAMES):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert gen72.jmap.qpos_index["main"][i] == m.jnt_qposadr[jid]
        assert gen72.jmap.qvel_index["main"][i] == m.jnt_dofadr[jid]
        assert m.actuator_trnid[gen72.jmap.ctrl_index["main"][i], 0] == jid
    assert list(gen72.jmap.ctrl_index["main"]) == list(range(7))


def test_joint_map_file_for_renamed_joints(lm3):
    import mujoco

    m = lm3.sim.model
    for i in range(6):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{i + 1}")
        assert lm3.jmap.qpos_index["main"][i] == m.jnt_qposadr[jid]
        assert m.actuator_trnid[lm3.jmap.ctrl_index["main"][i], 0] == jid
    # without the map file the description's names are not in the model
    with pytest.raises(ValueError, match="joint_1"):
        JointMap.load(m, lm3.desc, None)


def test_unknown_joint_lists_model_joints(gen72, tmp_path):
    bad = tmp_path / "map.yaml"
    bad.write_text("main:\n  joint3: no_such_joint\n", encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        JointMap.load(gen72.sim.model, gen72.desc, bad)
    text = str(exc.value)
    assert "no_such_joint" in text and "joint3" in text
    assert all(n in text for n in GEN72_NAMES)  # the model's joints are listed


def test_map_file_names_unknown_chain_or_joint(gen72, tmp_path):
    bad = tmp_path / "map.yaml"
    bad.write_text("left:\n  joint1: joint1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="left"):
        JointMap.load(gen72.sim.model, gen72.desc, bad)
    bad.write_text("main:\n  joint9: joint1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="joint9"):
        JointMap.load(gen72.sim.model, gen72.desc, bad)


def test_joint_without_position_actuator(tmp_path):
    import mujoco

    xml = tmp_path / "m.xml"
    xml.write_text("""<mujoco><worldbody><body name="a"><joint name="joint1" axis="0 0 1"/>
      <geom type="capsule" size="0.02 0.1" mass="0.1"/>
      <body name="b" pos="0 0 0.2"><joint name="joint2" axis="0 1 0"/>
        <geom type="sphere" size="0.02" mass="0.1"/></body>
      </body></worldbody>
      <actuator><position joint="joint1" kp="10"/><motor joint="joint2"/></actuator></mujoco>""", encoding="utf-8")
    desc = tmp_path / "d.arm.yaml"  # JSON is YAML
    desc.write_text(json.dumps({
        "format": "arm_description", "version": "1.0", "name": "t", "collision_margin": 0.0,
        "chains": {"main": {
            "mount": {"parent": "world", "xyz": [0, 0, 0], "rpy": [0, 0, 0]},
            "joints": [{"name": n, "type": "revolute", "lower": -1.0, "upper": 1.0, "velocity": 1.0,
                        "origin": {"xyz": [0, 0, 0], "rpy": [0, 0, 0]}} for n in ("joint1", "joint2")],
            "collision": [{"link": link, "shape": "sphere", "size": [0.02]} for link in ("base", "link1", "link2")],
            "named_poses": {"home": [0.0, 0.0]}}}}), encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(xml))
    with pytest.raises(ValueError, match="joint2.*position actuator"):
        JointMap.load(model, load_arm_description(desc), None)


# ---------------------------------------------------------------- start

def test_holds_initial_pose_without_setpoint(gen72):
    q0 = gen72.q()
    np.testing.assert_allclose(gen72.sim.data.ctrl[gen72.jmap.ctrl_index["main"]], q0)
    gen72.tick(21)  # the first tick has no elapsed time: 20 ticks of 10 steps
    assert gen72.sim.data.time == pytest.approx(0.2, abs=1e-6)
    assert np.max(np.abs(gen72.q() - q0)) < 1e-3
    gen72.tick(100)
    assert np.max(np.abs(gen72.q() - q0)) < 1e-3


def test_initial_pose_from_named_pose(gen72):
    home = np.array(gen72.desc.chains[0].named_poses["home"])
    set_initial_pose(gen72.sim.model, gen72.sim.data, gen72.jmap, gen72.desc, "home")
    np.testing.assert_allclose(gen72.q(), home)
    np.testing.assert_allclose(gen72.sim.data.ctrl[gen72.jmap.ctrl_index["main"]], home)
    with pytest.raises(ValueError, match="nope"):
        set_initial_pose(gen72.sim.model, gen72.sim.data, gen72.jmap, gen72.desc, "nope")


# ---------------------------------------------------------------- motion

def test_setpoint_tracked_and_expiry_holds(gen72):
    gen72.tick(2)
    q0 = gen72.q()
    target = q0 + np.array([0.3, 0.2, 0.3, -0.3, 0.3, 0.3, 0.3])
    gen72.stream(q0, target, 1.0, then_hold=1.0)
    assert np.max(np.abs(gen72.q() - target)) < 0.02
    assert gen72.status().fault is None

    far = target.copy()
    far[0] += 1.0
    for _ in range(10):  # a step streamed for 0.1 s, then nothing
        gen72.setpoint(far)
        gen72.tick()
    gen72.tick(50)  # expired after 0.1 s; the arm brakes and holds
    rest = gen72.q()
    gen72.tick(100)
    assert np.max(np.abs(gen72.q() - rest)) < 0.002
    assert abs(gen72.q()[0] - far[0]) > 0.3


def test_step_setpoint_within_description_limits(gen72):
    # a step: the simulated drive moves at most at the description's velocity and acceleration
    gen72.tick(2)
    q0 = gen72.q()
    j = gen72.desc.chains[0].joints[0]
    step = q0.copy()
    step[0] += 1.2
    peak_v, moved_at = 0.0, {}
    for k in range(150):
        gen72.setpoint(step)
        gen72.tick()
        peak_v = max(peak_v, abs(gen72.sim.data.qvel[gen72.jmap.qvel_index["main"][0]]))
        moved_at[k + 1] = gen72.q()[0] - q0[0]
    assert peak_v <= 1.05 * j.velocity
    t = 0.3  # 30 ticks: at most a t^2 / 2 from rest
    assert moved_at[30] <= 0.5 * j.acceleration * t * t + 0.01
    assert abs(gen72.q()[0] - step[0]) < 0.02


def _servo_kv(rig):
    """-biasprm[2] of the arm's position servos: the velocity gain the brake takes out and puts back."""
    return rig.sim.model.actuator_biasprm[rig.jmap.ctrl_index["main"], 2].copy()


def test_stop_brakes_and_holds(gen72):
    gen72.tick(2)
    q0 = gen72.q()
    target = q0 + np.array([1.0, 0.5, 0.0, -0.5, 0.0, 0.0, 0.0])
    gen72.stream(q0, gen72.q() + (target - q0) * 0.5, 0.4)  # moving fast at the stop
    assert np.max(np.abs(gen72.sim.data.qvel)) > 0.5
    gen72.core.on_stop("s1", gen72.t)
    assert gen72.status().stop.state == "issued"
    for _ in range(200):
        gen72.tick()
        if gen72.status().stop.state != "issued":
            break
    assert gen72.status().stop.state == "confirmed"
    at_confirm = gen72.q()
    gen72.tick(100)
    assert np.max(np.abs(gen72.q() - at_confirm)) < 0.002


def _l1_ramp_target(rig):
    """Like the L1 ramp, but deliberately not capped at 0.5 rad: every joint 20 % of its range toward the middle.

    The uncapped step is what reaches the description's full joint speed (about 2 rad/s), which the brake test needs."""
    q0 = rig.q()
    lo = np.array([j.lower for j in rig.desc.chains[0].joints])
    hi = np.array([j.upper for j in rig.desc.chains[0].joints])
    mid = (lo + hi) / 2
    step = 0.2 * (hi - lo)
    return q0 + np.where(mid >= q0, 1.0, -1.0) * step


def test_follows_a_ramp_at_most_of_the_description_velocity(gen72):
    # peak speed of a smoothstep over T is 1.5 * distance / T; 0.8 of the description's velocity at most
    gen72.tick(2)
    q0 = gen72.q()
    target = _l1_ramp_target(gen72)
    vmax = np.array([j.velocity for j in gen72.desc.chains[0].joints])
    seconds = max(1.2, float(np.max(1.5 * np.abs(target - q0) / (0.8 * vmax))))
    gen72.stream(q0, target, seconds, then_hold=0.3)
    gen72.tick(100)  # 1.0 s after the last setpoint (expired long ago)
    assert np.max(np.abs(gen72.q() - target)) < 0.02


@pytest.mark.parametrize("seconds,until", [(0.8, 0.5), (1.2, 0.4), (1.2, 0.5), (1.6, 0.6)])
def test_stop_confirmed_only_once_still_over_the_last_tick(gen72, seconds, until):
    gen72.tick(2)
    q0 = gen72.q()
    target = _l1_ramp_target(gen72)
    gen72.stream(q0, target, seconds, until=until)  # near the ramp's peak speed
    assert np.max(np.abs(gen72.sim.data.qvel)) > 0.5
    gen72.core.on_stop("s1", gen72.t)
    prev = gen72.q()
    for _ in range(200):
        gen72.tick()
        q = gen72.q()
        if gen72.status().stop.state == "confirmed":
            # what the L1 check measures: the truth's speed over the last control period
            assert np.max(np.abs(q - prev)) / DT < gen72.core.defaults.stop_velocity
            break
        prev = q
    assert gen72.status().stop.state == "confirmed"
    at_confirm = gen72.q()
    gen72.tick(100)
    assert np.max(np.abs(gen72.q() - at_confirm)) < 0.002


@pytest.mark.parametrize("kind", ["stop", "estop"])
def test_brake_of_a_light_wrist_with_a_stiff_servo(kind):
    # LM3's wrist: velocity gain kv 250-300 on 4e-4..1e-2 kg m^2 with force limits of 20-100 N*m. Braked from the L1
    # ramp's speed (about 2.2 rad/s), kv x velocity is far above the force limit. The servo must not take part in the
    # brake: a clamped force is integrated explicitly and turns the wrist's velocity around every physics step, a
    # cycle (|qvel| 3-5 rad/s, 0.005 rad) that outlasts the brake, so the stop was never confirmed.
    lm3 = Rig(LM3_XML, LM3_DESC, LM3_MAP, pose="safe")
    kv = _servo_kv(lm3)  # before the first tick: the boot hold brakes too
    assert np.all(kv != 0)  # the servos have a velocity gain; without one the asserts on it prove nothing
    lm3.tick(2)
    q0 = lm3.q()
    lm3.stream(q0, _l1_ramp_target(lm3), 1.6, until=0.5)
    assert np.max(np.abs(lm3.sim.data.qvel)) > 2.0
    getattr(lm3.core, f"on_{kind}")("s1" if kind == "stop" else "test", lm3.t)
    lm3.tick()
    assert np.all(_servo_kv(lm3) == 0)  # the brake takes the servos' damping out
    for _ in range(200):
        lm3.tick()
        if getattr(lm3.status(), kind).state != "issued":
            break
    assert getattr(lm3.status(), kind).state == "confirmed"
    at_confirm = lm3.q()
    lm3.tick(100)
    assert np.max(np.abs(lm3.sim.data.qvel)) < 0.01
    assert np.max(np.abs(lm3.q() - at_confirm)) < 0.002
    np.testing.assert_array_equal(_servo_kv(lm3), kv)  # restored once the brake is over: every hold has its kv


def test_kv_is_restored_when_a_setpoint_interrupts_a_brake():
    lm3 = Rig(LM3_XML, LM3_DESC, LM3_MAP, pose="safe")
    kv = _servo_kv(lm3)
    assert np.all(kv != 0)
    lm3.tick(2)
    lm3.stream(lm3.q(), _l1_ramp_target(lm3), 1.6, until=0.5)
    lm3.core.on_stop("s1", lm3.t)
    lm3.tick()
    assert np.all(_servo_kv(lm3) == 0)
    lm3.setpoint(lm3.q())  # a track command arrives before the brake ended
    lm3.tick()
    np.testing.assert_array_equal(_servo_kv(lm3), kv)


def test_estop_latched_until_release(gen72):
    gen72.tick(2)
    q0 = gen72.q()
    target = q0 + np.array([0.8, 0.4, 0.0, -0.4, 0.0, 0.0, 0.0])
    gen72.stream(q0, (q0 + target) / 2, 0.3)
    gen72.core.on_estop("test", gen72.t)
    for _ in range(200):
        gen72.tick()
        if gen72.status().estop.state == "confirmed":
            break
    assert gen72.status().estop.state == "confirmed"
    latched_at = gen72.q()
    for _ in range(100):  # setpoints keep coming: dropped while latched
        gen72.setpoint(target)
        gen72.tick()
    assert np.max(np.abs(gen72.q() - latched_at)) < 0.002
    assert gen72.status().estop is not None

    gen72.core.on_release("r1", gen72.t)
    s = gen72.status()
    assert s.estop is None and s.release.id == "r1" and s.release.state == "done"
    gen72.tick(50)
    assert np.max(np.abs(gen72.q() - latched_at)) < 0.002
    goal = latched_at + np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    gen72.stream(latched_at, goal, 0.5, then_hold=1.0)
    assert np.max(np.abs(gen72.q() - goal)) < 0.02


def test_setpoint_outside_limits_refused(gen72):
    gen72.tick(2)
    q0 = gen72.q()
    bad = q0.copy()
    bad[1] = gen72.desc.chains[0].joints[1].upper + 0.1
    for _ in range(50):
        gen72.setpoint(bad)
        gen72.tick()
    assert gen72.status().fault == "setpoint_refused:limits"
    assert np.max(np.abs(gen72.q() - q0)) < 1e-3


def test_state_velocity_is_measured(gen72):
    gen72.tick(2)
    q0 = gen72.q()
    gen72.stream(q0, q0 + np.array([0.6, 0.0, 0.0, -0.4, 0.0, 0.0, 0.0]), 0.25)
    js = gen72.tick()
    c = js.chains["main"]
    assert c.names == GEN72_NAMES
    np.testing.assert_allclose(c.position, gen72.q())
    np.testing.assert_allclose(c.velocity, gen72.sim.data.qvel[gen72.jmap.qvel_index["main"]])
    assert max(abs(v) for v in c.velocity) > 0.1
    assert js.stamp == pytest.approx(gen72.t + 1e6)


# ---------------------------------------------------------------- node ports

def _input(port, value):
    return {"type": "INPUT", "id": port, "value": value, "metadata": {}}


class Clock:
    def __init__(self):
        self.t = 50.0

    def __call__(self):
        return self.t


@pytest.fixture
def node(tmp_path):
    clock = Clock()
    sent = []
    sim = MuJoCoSimulator(str(GEN72_XML))
    env = {"ROBOT_DESCRIPTION": str(GEN72_DESC), "SIM_INITIAL_POSE": "home",
           "ARM_TRUTH_LOG": str(tmp_path / "truth.jsonl")}
    n = contract_node_from_env(sim, env, out=lambda port, value: sent.append((port, value)),
                               clock=clock, wall=lambda: clock.t + 1e6)
    n.clock, n.sent, n.sim, n.truth_path = clock, sent, sim, tmp_path / "truth.jsonl"

    def feed(event):
        clock.t += 0.001
        return n.handle(event)

    def tick(k=1):
        for _ in range(k):
            clock.t += DT
            n.handle(_input("tick", pa.array([], type=pa.uint8())))

    n.feed, n.tick = feed, tick
    yield n
    n.close()


def _last(sent, port):
    return [v for p, v in sent if p == port][-1]


def test_contract_node_from_env_without_description_is_none():
    sim = MuJoCoSimulator(str(GEN72_XML))
    assert contract_node_from_env(sim, {}, out=lambda p, v: None) is None


def test_contract_node_needs_the_map_for_renamed_joints():
    sim = MuJoCoSimulator(str(LM3_XML))
    with pytest.raises(ValueError, match="joint_1"):
        contract_node_from_env(sim, {"ROBOT_DESCRIPTION": str(LM3_DESC)}, out=lambda p, v: None)


def test_contract_node_from_env_with_map_and_pose():
    # LM3: renamed joints, start pose from the description (not the model's keyframe). No motion here: under
    # MuJoCo's default Euler integrator lm3.xml's actuator damping (kv) is unstable once the arm moves.
    clock, sent = Clock(), []
    sim = MuJoCoSimulator(str(LM3_XML))
    sim.data.qpos[:] = 0.0  # not the keyframe: SIM_INITIAL_POSE must win
    env = {"ROBOT_DESCRIPTION": str(LM3_DESC), "ARM_JOINT_MAP": str(LM3_MAP), "SIM_INITIAL_POSE": "safe"}
    n = contract_node_from_env(sim, env, out=lambda port, value: sent.append((port, value)), clock=clock)
    for _ in range(3):
        clock.t += DT
        n.handle(_input("tick", pa.array([], type=pa.uint8())))
    js = decode_state(_last(sent, "arm_joint_state"))
    assert js.chains["main"].names == tuple(f"joint{i}" for i in range(1, 7))
    safe = load_arm_description(LM3_DESC).chains[0].named_poses["safe"]
    np.testing.assert_allclose(js.chains["main"].position, safe, atol=1e-6)
    n.close()


def test_contract_node_ports(node):
    home = np.array(load_arm_description(GEN72_DESC).chains[0].named_poses["home"])
    names = GEN72_NAMES
    node.tick(3)
    js = decode_state(_last(node.sent, "arm_joint_state"))
    assert js.chains["main"].names == names
    np.testing.assert_allclose(js.chains["main"].position, home, atol=1e-3)
    st = decode_status(_last(node.sent, "arm_status"))
    assert st.contract == "1.0" and st.mode == "setpoint" and st.enabled and st.fault is None

    # the legacy control port is ignored, with one warning
    ctrl_before = node.sim.data.ctrl.copy()
    node.feed(_input("control_input", pa.array(np.zeros(7))))
    node.feed(_input("control_input", pa.array(np.zeros(7))))
    np.testing.assert_allclose(node.sim.data.ctrl, ctrl_before)
    assert node.control_input_warnings == 1

    goal = home + np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    for seq in range(100):
        node.feed(_input("joint_setpoint", encode(Setpoint(seq, 0.1, {"main": ChainTarget(names, tuple(goal))}))))
        node.tick()
    js = decode_state(_last(node.sent, "arm_joint_state"))
    assert abs(js.chains["main"].position[0] - goal[0]) < 0.02

    node.feed(_input("joint_setpoint", pa.array(list(b"not json"), type=pa.uint8())))
    assert decode_status(_last(node.sent, "arm_status")).fault == "setpoint_refused:format"

    node.feed(_input("stop", encode_request("s1")))
    assert decode_status(_last(node.sent, "arm_status")).stop.state == "issued"
    node.tick(30)
    assert decode_status(_last(node.sent, "arm_status")).stop.state == "confirmed"

    node.feed(_input("estop", pa.array(list(b"garbage"), type=pa.uint8())))
    st = decode_status(_last(node.sent, "arm_status"))
    assert st.estop is not None and st.estop.reason == "malformed_estop"
    node.tick(30)
    node.feed(_input("release", encode_request("r1")))
    st = decode_status(_last(node.sent, "arm_status"))
    assert st.estop is None and st.release.state == "done"

    node.feed({"type": "INPUT_CLOSED", "id": "joint_setpoint"})
    assert decode_status(_last(node.sent, "arm_status")).stop.id == "upstream_lost:joint_setpoint"

    rows = [json.loads(line) for line in node.truth_path.read_text().splitlines()]
    assert len(rows) >= 100 and set(rows[-1]["chains"]) == {"main"} and len(rows[-1]["chains"]["main"]) == 7
    assert node.feed({"type": "STOP"}) is False


def test_contract_node_status_cadence(node):
    node.tick(1)
    n0 = sum(1 for p, _ in node.sent if p == "arm_status")
    node.tick(50)  # 0.5 s, nothing changes
    n1 = sum(1 for p, _ in node.sent if p == "arm_status")
    assert 4 <= n1 - n0 <= 6
    assert sum(1 for p, _ in node.sent if p == "arm_joint_state") == 51
    node.feed(_input("estop", encode_estop("x")))
    assert decode_status(_last(node.sent, "arm_status")).estop.reason == "x"


def test_contract_node_repeated_stop_and_estop_are_one(node):
    # the gate re-sends stop (same id) and estop until the adapter reports them; a copy changes nothing
    home = np.array(load_arm_description(GEN72_DESC).chains[0].named_poses["home"])
    goal = home + np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    for seq in range(30):
        node.feed(_input("joint_setpoint", encode(Setpoint(seq, 0.1, {"main": ChainTarget(GEN72_NAMES,
                                                                                            tuple(goal))}))))
        node.tick()
    n0 = len(node.sent)
    node.feed(_input("stop", encode_request("s1")))
    node.tick(2)
    node.feed(_input("stop", encode_request("s1")))  # re-sent while the first may still be issued
    node.tick(40)
    assert decode_status(_last(node.sent, "arm_status")).stop.state == "confirmed"
    held = decode_state(_last(node.sent, "arm_joint_state")).chains["main"].position
    node.feed(_input("stop", encode_request("s1")))  # a late copy
    node.tick(50)
    states = [decode_status(v).stop.state for p, v in node.sent[n0:] if p == "arm_status"]
    k = states.index("confirmed")
    assert set(states[:k]) == {"issued"} and set(states[k:]) == {"confirmed"}  # never back to issued
    now = decode_state(_last(node.sent, "arm_joint_state")).chains["main"].position
    assert np.max(np.abs(np.array(now) - np.array(held))) < 0.002

    node.feed(_input("estop", encode_estop("a")))
    node.tick(30)
    node.feed(_input("estop", encode_estop("b")))  # re-sent (or a second source): the first reason stays
    st = decode_status(_last(node.sent, "arm_status"))
    assert st.estop.reason == "a" and st.estop.state == "confirmed"


def test_contract_node_huge_integer_is_refused_not_a_crash(node):
    node.tick(2)
    raw = b'{"seq":1,"expires_in":0.1,"chains":{"main":{"names":["joint1"],"position":[1' + b"0" * 400 + b']}}}'
    assert node.feed(_input("joint_setpoint", pa.array(list(raw), type=pa.uint8()))) is True
    assert decode_status(_last(node.sent, "arm_status")).fault == "setpoint_refused:not_finite"
    big_expiry = Setpoint(2, 100.0, {"main": ChainTarget(GEN72_NAMES, tuple([0.0] * 7))})
    assert node.feed(_input("joint_setpoint", encode(big_expiry))) is True
    assert decode_status(_last(node.sent, "arm_status")).fault == "setpoint_refused:format"
