"""dora-mujoco as a setpoint adapter of the arm controller contract 1.1 (no dora: the node's parts are driven here)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from dora_moveit.conformance import REF_ARM_PACKAGE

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
REF_PACKAGE = REF_ARM_PACKAGE
REF_XML = REF_PACKAGE / "sim" / "ref_arm.xml"
REF_DESC = REF_PACKAGE / "arms" / "ref_arm.arm.yaml"
RENAMED_MAP = Path(__file__).parent / "renamed.sim_joints.yaml"

REF_NAMES = ("j1", "j2", "j3", "j4")
RENAMED_NAMES = ("axis_a", "axis_b", "axis_c", "axis_d")  # the renamed copy's joints for j1..j4
DT = 0.01  # the contract dataflows' tick


def write_renamed_xml(directory: Path) -> Path:
    """The reference model with its joints j1..j4 renamed to axis_a..axis_d (the actuators' ``joint=`` too)."""
    names = dict(zip(REF_NAMES, RENAMED_NAMES))
    text = re.sub(r'\b(name|joint)="(j[1-4])"', lambda m: f'{m.group(1)}="{names[m.group(2)]}"',
                  REF_XML.read_text(encoding="utf-8"))
    assert all(f'joint="{n}"' in text for n in RENAMED_NAMES)
    path = Path(directory) / "renamed.xml"
    path.write_text(text, encoding="utf-8")
    return path


# A light wrist on a stiff position servo, invented for the brake tests: one hinge, inertia 1e-3 kg m^2 about it,
# servo kp 4000 and kv 200 with a force limit of 5 N*m. timestep * kv (0.4) is far above the inertia, and kv times
# the ramp's speed (about 2.2 rad/s) is far above the force limit.
LIGHT_WRIST_XML = """<mujoco model="light_wrist">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <worldbody>
    <body name="wrist_link" pos="0 0 0.1">
      <joint name="wrist" type="hinge" axis="0 0 1" limited="true" range="-6 6"/>
      <inertial pos="0 0 0" mass="0.2" diaginertia="0.002 0.002 0.001"/>
      <geom type="cylinder" size="0.03 0.02" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <actuator>
    <position name="wrist_act" joint="wrist" kp="4000" kv="200" ctrllimited="true" ctrlrange="-6 6"
              forcelimited="true" forcerange="-5 5"/>
  </actuator>
</mujoco>
"""
LIGHT_WRIST_DESC = {
    "format": "arm_description", "version": "1.0", "name": "light_wrist", "collision_margin": 0.0,
    "chains": {"main": {
        "mount": {"parent": "world", "xyz": [0, 0, 0], "rpy": [0, 0, 0]},
        "joints": [{"name": "wrist", "type": "revolute", "lower": -6.0, "upper": 6.0, "velocity": 3.0,
                    "effort": 5.0, "acceleration": 10.0, "origin": {"xyz": [0, 0, 0.1], "rpy": [0, 0, 0]}}],
        "collision": [{"link": link, "shape": "sphere", "size": [0.03]} for link in ("base", "link1")],
        "named_poses": {"home": [-1.0]}}}}


def write_light_wrist(directory: Path) -> tuple:
    """(MJCF, arm description) of the light wrist."""
    xml, desc = Path(directory) / "light_wrist.xml", Path(directory) / "light_wrist.arm.yaml"
    xml.write_text(LIGHT_WRIST_XML, encoding="utf-8")
    desc.write_text(json.dumps(LIGHT_WRIST_DESC), encoding="utf-8")  # JSON is YAML
    return xml, desc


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
def ref():
    return Rig(REF_XML, REF_DESC)


@pytest.fixture
def renamed(tmp_path):
    return Rig(write_renamed_xml(tmp_path), REF_DESC, RENAMED_MAP)


# ---------------------------------------------------------------- joint map

def test_joint_map_same_names(ref):
    m = ref.sim.model
    import mujoco

    for i, name in enumerate(REF_NAMES):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert ref.jmap.qpos_index["main"][i] == m.jnt_qposadr[jid]
        assert ref.jmap.qvel_index["main"][i] == m.jnt_dofadr[jid]
        assert m.actuator_trnid[ref.jmap.ctrl_index["main"][i], 0] == jid
    assert list(ref.jmap.ctrl_index["main"]) == list(range(4))


def test_joint_map_file_for_renamed_joints(renamed):
    import mujoco

    m = renamed.sim.model
    for i, name in enumerate(RENAMED_NAMES):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert renamed.jmap.qpos_index["main"][i] == m.jnt_qposadr[jid]
        assert m.actuator_trnid[renamed.jmap.ctrl_index["main"][i], 0] == jid
    # without the map file the description's names are not in the model
    with pytest.raises(ValueError, match="axis_a"):
        JointMap.load(m, renamed.desc, None)


def test_unknown_joint_lists_model_joints(ref, tmp_path):
    bad = tmp_path / "map.yaml"
    bad.write_text("main:\n  j3: no_such_joint\n", encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        JointMap.load(ref.sim.model, ref.desc, bad)
    text = str(exc.value)
    assert "no_such_joint" in text and "'j3'" in text
    assert all(f"'{n}'" in text for n in REF_NAMES)  # the model's joints are listed


def test_map_file_names_unknown_chain_or_joint(ref, tmp_path):
    bad = tmp_path / "map.yaml"
    bad.write_text("left:\n  j1: j1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="left"):
        JointMap.load(ref.sim.model, ref.desc, bad)
    bad.write_text("main:\n  j9: j1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="j9"):
        JointMap.load(ref.sim.model, ref.desc, bad)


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

def test_holds_initial_pose_without_setpoint(ref):
    q0 = ref.q()
    np.testing.assert_allclose(ref.sim.data.ctrl[ref.jmap.ctrl_index["main"]], q0)
    ref.tick(21)  # the first tick has no elapsed time: 20 ticks of 10 steps
    assert ref.sim.data.time == pytest.approx(0.2, abs=1e-6)
    assert np.max(np.abs(ref.q() - q0)) < 1e-3
    ref.tick(100)
    assert np.max(np.abs(ref.q() - q0)) < 1e-3


def test_initial_pose_from_named_pose(ref):
    # "ready", not "home": the model's keyframe is already home
    ready = np.array(ref.desc.chains[0].named_poses["ready"])
    assert np.max(np.abs(ref.q() - ready)) > 0.1
    set_initial_pose(ref.sim.model, ref.sim.data, ref.jmap, ref.desc, "ready")
    np.testing.assert_allclose(ref.q(), ready)
    np.testing.assert_allclose(ref.sim.data.ctrl[ref.jmap.ctrl_index["main"]], ready)
    with pytest.raises(ValueError, match="nope"):
        set_initial_pose(ref.sim.model, ref.sim.data, ref.jmap, ref.desc, "nope")


# ---------------------------------------------------------------- motion

def test_setpoint_tracked_and_expiry_holds(ref):
    ref.tick(2)
    q0 = ref.q()
    target = q0 + np.array([0.3, 0.2, 0.3, -0.3])
    ref.stream(q0, target, 1.0, then_hold=1.0)
    assert np.max(np.abs(ref.q() - target)) < 0.02
    assert ref.status().fault is None

    far = target.copy()
    far[0] += 1.0
    for _ in range(10):  # a step streamed for 0.1 s, then nothing
        ref.setpoint(far)
        ref.tick()
    ref.tick(50)  # expired after 0.1 s; the arm brakes and holds
    rest = ref.q()
    ref.tick(100)
    assert np.max(np.abs(ref.q() - rest)) < 0.002
    assert abs(ref.q()[0] - far[0]) > 0.3


def test_step_setpoint_within_description_limits(ref):
    # a step: the simulated drive moves at most at the description's velocity and acceleration
    ref.tick(2)
    q0 = ref.q()
    j = ref.desc.chains[0].joints[0]
    step = q0.copy()
    step[0] += 1.2
    peak_v, moved_at = 0.0, {}
    for k in range(150):
        ref.setpoint(step)
        ref.tick()
        peak_v = max(peak_v, abs(ref.sim.data.qvel[ref.jmap.qvel_index["main"][0]]))
        moved_at[k + 1] = ref.q()[0] - q0[0]
    assert peak_v <= 1.05 * j.velocity
    t = 0.3  # 30 ticks: at most a t^2 / 2 from rest
    assert moved_at[30] <= 0.5 * j.acceleration * t * t + 0.01
    assert abs(ref.q()[0] - step[0]) < 0.02


def _servo_kv(rig):
    """-biasprm[2] of the arm's position servos: the velocity gain the brake takes out and puts back."""
    return rig.sim.model.actuator_biasprm[rig.jmap.ctrl_index["main"], 2].copy()


def test_stop_brakes_and_holds(ref):
    ref.tick(2)
    q0 = ref.q()
    target = q0 + np.array([1.0, 0.5, 0.0, -0.5])
    ref.stream(q0, ref.q() + (target - q0) * 0.5, 0.4)  # moving fast at the stop
    assert np.max(np.abs(ref.sim.data.qvel)) > 0.5
    ref.core.on_stop("s1", ref.t)
    assert ref.status().stop.state == "issued"
    for _ in range(200):
        ref.tick()
        if ref.status().stop.state != "issued":
            break
    assert ref.status().stop.state == "confirmed"
    at_confirm = ref.q()
    ref.tick(100)
    assert np.max(np.abs(ref.q() - at_confirm)) < 0.002


def _l1_ramp_target(rig):
    """Like the L1 ramp, but deliberately not capped at 0.5 rad: every joint 20 % of its range toward the middle.

    The uncapped step is what reaches the description's full joint speed (the first joint's 2 rad/s on the shortest
    ramp), which the brake tests need."""
    q0 = rig.q()
    lo = np.array([j.lower for j in rig.desc.chains[0].joints])
    hi = np.array([j.upper for j in rig.desc.chains[0].joints])
    mid = (lo + hi) / 2
    step = 0.2 * (hi - lo)
    return q0 + np.where(mid >= q0, 1.0, -1.0) * step


def test_follows_a_ramp_at_most_of_the_description_velocity(ref):
    # peak speed of a smoothstep over T is 1.5 * distance / T; 0.8 of the description's velocity at most
    ref.tick(2)
    q0 = ref.q()
    target = _l1_ramp_target(ref)
    vmax = np.array([j.velocity for j in ref.desc.chains[0].joints])
    seconds = max(1.2, float(np.max(1.5 * np.abs(target - q0) / (0.8 * vmax))))
    ref.stream(q0, target, seconds, then_hold=0.3)
    ref.tick(100)  # 1.0 s after the last setpoint (expired long ago)
    assert np.max(np.abs(ref.q() - target)) < 0.02


@pytest.mark.parametrize("seconds,until", [(0.8, 0.5), (1.2, 0.4), (1.2, 0.5), (1.6, 0.6)])
def test_stop_confirmed_only_once_still_over_the_last_tick(ref, seconds, until):
    ref.tick(2)
    q0 = ref.q()
    target = _l1_ramp_target(ref)
    ref.stream(q0, target, seconds, until=until)  # near the ramp's peak speed
    assert np.max(np.abs(ref.sim.data.qvel)) > 0.5
    ref.core.on_stop("s1", ref.t)
    prev = ref.q()
    for _ in range(200):
        ref.tick()
        q = ref.q()
        if ref.status().stop.state == "confirmed":
            # what the L1 check measures: the truth's speed over the last control period
            assert np.max(np.abs(q - prev)) / DT < ref.core.defaults.stop_velocity
            break
        prev = q
    assert ref.status().stop.state == "confirmed"
    at_confirm = ref.q()
    ref.tick(100)
    assert np.max(np.abs(ref.q() - at_confirm)) < 0.002


@pytest.mark.parametrize("kind", ["stop", "estop"])
def test_brake_of_a_light_wrist_with_a_stiff_servo(kind, tmp_path):
    # The light wrist (LIGHT_WRIST_XML): velocity gain kv 200 on 1e-3 kg m^2 with a force limit of 5 N*m. Braked from
    # the L1 ramp's speed (about 2.2 rad/s), kv x velocity is far above the force limit. The servo must not take part
    # in the brake: a clamped force is integrated explicitly and turns the wrist's velocity around every physics
    # step, a cycle that outlasts the brake, so the stop would never be confirmed.
    wrist = Rig(*write_light_wrist(tmp_path), pose="home")
    kv = _servo_kv(wrist)  # before the first tick: the boot hold brakes too
    assert np.all(kv != 0)  # the servos have a velocity gain; without one the asserts on it prove nothing
    wrist.tick(2)
    q0 = wrist.q()
    wrist.stream(q0, _l1_ramp_target(wrist), 1.6, until=0.5)
    assert np.max(np.abs(wrist.sim.data.qvel)) > 2.0
    getattr(wrist.core, f"on_{kind}")("s1" if kind == "stop" else "test", wrist.t)
    wrist.tick()
    assert np.all(_servo_kv(wrist) == 0)  # the brake takes the servos' damping out
    for _ in range(200):
        wrist.tick()
        if getattr(wrist.status(), kind).state != "issued":
            break
    assert getattr(wrist.status(), kind).state == "confirmed"
    at_confirm = wrist.q()
    wrist.tick(100)
    assert np.max(np.abs(wrist.sim.data.qvel)) < 0.01
    assert np.max(np.abs(wrist.q() - at_confirm)) < 0.002
    np.testing.assert_array_equal(_servo_kv(wrist), kv)  # restored once the brake is over: every hold has its kv


def test_kv_is_restored_when_a_setpoint_interrupts_a_brake(tmp_path):
    wrist = Rig(*write_light_wrist(tmp_path), pose="home")
    kv = _servo_kv(wrist)
    assert np.all(kv != 0)
    wrist.tick(2)
    wrist.stream(wrist.q(), _l1_ramp_target(wrist), 1.6, until=0.5)
    wrist.setpoint([7.0])  # outside the limits: refused, the arm holds where it is
    wrist.tick()
    assert wrist.status().fault == "setpoint_refused:limits"
    assert np.all(_servo_kv(wrist) == 0)
    wrist.setpoint(wrist.q())  # a track command arrives before the brake ended
    wrist.tick()
    np.testing.assert_array_equal(_servo_kv(wrist), kv)


def test_setpoints_while_the_stop_is_issued_are_dropped(tmp_path):
    # inputs can arrive out of order: setpoints sent before the stop may reach the adapter after it
    wrist = Rig(*write_light_wrist(tmp_path), pose="home")
    wrist.tick(2)
    target = _l1_ramp_target(wrist)
    wrist.stream(wrist.q(), target, 1.6, until=0.5)
    wrist.core.on_stop("s1", wrist.t)
    wrist.tick()
    braking = np.all(_servo_kv(wrist) == 0)
    states = []
    for _ in range(200):
        wrist.setpoint(target)
        wrist.tick()
        states.append(wrist.status().stop.state)
        if states[-1] != "issued":
            break
    assert braking and states[-1] == "confirmed" and wrist.status().fault is None
    at_confirm = wrist.q()
    wrist.tick(50)
    assert np.max(np.abs(wrist.q() - at_confirm)) < 0.002
    assert np.max(np.abs(wrist.q() - target)) > 0.1
    goal = at_confirm + 0.2  # after the stop ended, a newer setpoint is followed
    wrist.stream(at_confirm, goal, 0.5, then_hold=0.5)
    assert np.max(np.abs(wrist.q() - goal)) < 0.02


def test_estop_latched_until_release(ref):
    ref.tick(2)
    q0 = ref.q()
    target = q0 + np.array([0.8, 0.4, 0.0, -0.4])
    ref.stream(q0, (q0 + target) / 2, 0.3)
    ref.core.on_estop("test", ref.t)
    for _ in range(200):
        ref.tick()
        if ref.status().estop.state == "confirmed":
            break
    assert ref.status().estop.state == "confirmed"
    latched_at = ref.q()
    for _ in range(100):  # setpoints keep coming: dropped while latched
        ref.setpoint(target)
        ref.tick()
    assert np.max(np.abs(ref.q() - latched_at)) < 0.002
    assert ref.status().estop is not None

    ref.core.on_release("r1", ref.t)
    s = ref.status()
    assert s.estop is None and s.release.id == "r1" and s.release.state == "done"
    ref.tick(50)
    assert np.max(np.abs(ref.q() - latched_at)) < 0.002
    goal = latched_at + np.array([0.1, 0.0, 0.0, 0.0])
    ref.stream(latched_at, goal, 0.5, then_hold=1.0)
    assert np.max(np.abs(ref.q() - goal)) < 0.02


def test_setpoint_outside_limits_refused(ref):
    ref.tick(2)
    q0 = ref.q()
    bad = q0.copy()
    bad[1] = ref.desc.chains[0].joints[1].upper + 0.1
    for _ in range(50):
        ref.setpoint(bad)
        ref.tick()
    assert ref.status().fault == "setpoint_refused:limits"
    assert np.max(np.abs(ref.q() - q0)) < 1e-3


def test_state_velocity_is_measured(ref):
    ref.tick(2)
    q0 = ref.q()
    ref.stream(q0, q0 + np.array([0.6, 0.0, 0.0, -0.4]), 0.25)
    js = ref.tick()
    c = js.chains["main"]
    assert c.names == REF_NAMES
    np.testing.assert_allclose(c.position, ref.q())
    np.testing.assert_allclose(c.velocity, ref.sim.data.qvel[ref.jmap.qvel_index["main"]])
    assert max(abs(v) for v in c.velocity) > 0.1
    assert js.stamp == pytest.approx(ref.t + 1e6)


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
    sim = MuJoCoSimulator(str(REF_XML))
    env = {"ROBOT_DESCRIPTION": str(REF_DESC), "SIM_INITIAL_POSE": "ready",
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
    sim = MuJoCoSimulator(str(REF_XML))
    assert contract_node_from_env(sim, {}, out=lambda p, v: None) is None


def test_contract_node_needs_the_map_for_renamed_joints(tmp_path):
    sim = MuJoCoSimulator(str(write_renamed_xml(tmp_path)))
    with pytest.raises(ValueError, match="axis_a"):
        contract_node_from_env(sim, {"ROBOT_DESCRIPTION": str(REF_DESC)}, out=lambda p, v: None)


def test_contract_node_from_env_with_map_and_pose(tmp_path):
    # the renamed copy: renamed joints, start pose from the description (not the model's keyframe, which is home)
    clock, sent = Clock(), []
    sim = MuJoCoSimulator(str(write_renamed_xml(tmp_path)))
    sim.data.qpos[:] = 0.0  # not the keyframe: SIM_INITIAL_POSE must win
    env = {"ROBOT_DESCRIPTION": str(REF_DESC), "ARM_JOINT_MAP": str(RENAMED_MAP), "SIM_INITIAL_POSE": "ready"}
    n = contract_node_from_env(sim, env, out=lambda port, value: sent.append((port, value)), clock=clock)
    for _ in range(3):
        clock.t += DT
        n.handle(_input("tick", pa.array([], type=pa.uint8())))
    js = decode_state(_last(sent, "arm_joint_state"))
    assert js.chains["main"].names == REF_NAMES
    ready = load_arm_description(REF_DESC).chains[0].named_poses["ready"]
    np.testing.assert_allclose(js.chains["main"].position, ready, atol=1e-6)
    n.close()


def test_contract_node_ports(node):
    ready = np.array(load_arm_description(REF_DESC).chains[0].named_poses["ready"])
    names = REF_NAMES
    node.tick(3)
    js = decode_state(_last(node.sent, "arm_joint_state"))
    assert js.chains["main"].names == names
    np.testing.assert_allclose(js.chains["main"].position, ready, atol=1e-3)
    st = decode_status(_last(node.sent, "arm_status"))
    assert st.contract == "1.2" and st.mode == "setpoint" and st.enabled and st.fault is None

    # the legacy control port is ignored, with one warning
    ctrl_before = node.sim.data.ctrl.copy()
    node.feed(_input("control_input", pa.array(np.zeros(4))))
    node.feed(_input("control_input", pa.array(np.zeros(4))))
    np.testing.assert_allclose(node.sim.data.ctrl, ctrl_before)
    assert node.control_input_warnings == 1

    goal = ready + np.array([0.1, 0.0, 0.0, 0.0])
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
    assert len(rows) >= 100 and set(rows[-1]["chains"]) == {"main"} and len(rows[-1]["chains"]["main"]) == 4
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
    ready = np.array(load_arm_description(REF_DESC).chains[0].named_poses["ready"])
    goal = ready + np.array([0.4, 0.0, 0.0, 0.0])
    for seq in range(30):
        node.feed(_input("joint_setpoint", encode(Setpoint(seq, 0.1, {"main": ChainTarget(REF_NAMES, tuple(goal))}))))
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


def test_contract_node_drops_setpoints_while_the_stop_is_issued(node):
    ready = np.array(load_arm_description(REF_DESC).chains[0].named_poses["ready"])
    goal = ready + np.array([0.6, 0.0, 0.0, 0.0])

    def setpoint(seq, q):
        node.feed(_input("joint_setpoint", encode(Setpoint(seq, 0.1, {"main": ChainTarget(REF_NAMES, tuple(q))}))))

    for seq in range(20):
        setpoint(seq, ready + (goal - ready) * seq / 40)
        node.tick()
    n0 = len(node.sent)
    node.feed(_input("stop", encode_request("s1")))
    for seq in range(20, 30):  # the rest of the ramp, sent before the stop but arriving after it
        setpoint(seq, ready + (goal - ready) * seq / 40)
        node.tick()
    node.tick(40)
    states = [decode_status(v).stop.state for p, v in node.sent[n0:] if p == "arm_status"]
    assert "failed" not in states and states[-1] == "confirmed"
    assert all(decode_status(v).fault is None for p, v in node.sent[n0:] if p == "arm_status")
    held = np.array(decode_state(_last(node.sent, "arm_joint_state")).chains["main"].position)
    assert held[0] < ready[0] + (goal[0] - ready[0]) * 29 / 40 - 0.05  # the late setpoints were not followed
    for seq in range(30, 130):  # after the stop ended: followed
        setpoint(seq, goal)
        node.tick()
    js = decode_state(_last(node.sent, "arm_joint_state"))
    assert abs(js.chains["main"].position[0] - goal[0]) < 0.02


def test_contract_node_huge_integer_is_refused_not_a_crash(node):
    node.tick(2)
    raw = b'{"seq":1,"expires_in":0.1,"chains":{"main":{"names":["j1"],"position":[1' + b"0" * 400 + b']}}}'
    assert node.feed(_input("joint_setpoint", pa.array(list(raw), type=pa.uint8()))) is True
    assert decode_status(_last(node.sent, "arm_status")).fault == "setpoint_refused:not_finite"
    big_expiry = Setpoint(2, 100.0, {"main": ChainTarget(REF_NAMES, tuple([0.0] * 4))})
    assert node.feed(_input("joint_setpoint", encode(big_expiry))) is True
    assert decode_status(_last(node.sent, "arm_status")).fault == "setpoint_refused:format"


# ---------------------------------------------------------------- contract 1.2 source stamps

def test_sim_state_is_stamped_at_read(node):
    node.tick(1)
    first = decode_state(_last(node.sent, "arm_joint_state")).source
    assert first is not None and first.seq == 1
    node.clock.t += 0.01
    read_ns = int(round(node.clock() * 1e9))  # the clock reading of this tick's read
    node.handle(_input("tick", pa.array([], type=pa.uint8())))
    after_ns = int(round(node.clock() * 1e9))
    s = decode_state(_last(node.sent, "arm_joint_state")).source
    assert s.seq == 2
    assert first.stamp_mono_ns < s.stamp_mono_ns == read_ns <= after_ns
    assert s.source_instance == first.source_instance and s.boot_id == first.boot_id


def test_sim_status_seq_rises_by_one(node):
    node.tick(1)
    seqs = [decode_status(_last(node.sent, "arm_status")).source.seq]
    node.feed(_input("stop", encode_request("s1")))  # changes the status: sent
    seqs.append(decode_status(_last(node.sent, "arm_status")).source.seq)
    n = sum(1 for p, _ in node.sent if p == "arm_status")
    node.feed(_input("control_input", pa.array(np.zeros(4))))  # nothing changes, period not elapsed: not sent
    assert sum(1 for p, _ in node.sent if p == "arm_status") == n
    node.tick(30)
    statuses = [decode_status(v) for p, v in node.sent if p == "arm_status"]
    seqs = [s.source.seq for s in statuses]
    assert seqs == list(range(1, len(seqs) + 1)) and len(seqs) >= 3
    stop = [s.stop for s in statuses if s.stop is not None]
    assert all(st.stamp_mono_ns is not None for st in stop)
    stamps = [s.source.stamp_mono_ns for s in statuses]
    assert stamps == sorted(stamps)
