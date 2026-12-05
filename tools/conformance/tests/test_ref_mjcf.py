import sys
from pathlib import Path
from dora_moveit.conformance import REF_ARM_PACKAGE

import pytest

ROOT = Path(__file__).resolve().parents[3]
PKG = REF_ARM_PACKAGE
sys.path.insert(0, str(ROOT / "tools" / "description"))

from dora_moveit.description.arm import load_arm_description  # noqa: E402
from to_mjcf import arm_to_mjcf  # noqa: E402

try:
    import mujoco
    HAVE_MUJOCO = True
except ImportError:  # pragma: no cover
    HAVE_MUJOCO = False

ARM = PKG / "arms" / "ref_arm.arm.yaml"
XML = PKG / "sim" / "ref_arm.xml"


def test_committed_mjcf_matches_generator():
    assert arm_to_mjcf(load_arm_description(ARM)) == XML.read_text()


def test_generator_is_deterministic():
    desc = load_arm_description(ARM)
    assert arm_to_mjcf(desc) == arm_to_mjcf(desc)


@pytest.mark.skipif(not HAVE_MUJOCO, reason="mujoco not installed")
def test_model_tracks_a_step():
    chain = load_arm_description(ARM).chains[0]
    model = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(model)
    n = len(chain.joints)
    assert model.nu == n and model.nkey == 1
    mujoco.mj_resetDataKeyframe(model, data, 0)
    assert list(data.qpos[:n]) == pytest.approx(list(chain.named_poses["home"]), abs=1e-9)
    ready = chain.named_poses["ready"]
    data.ctrl[:n] = ready
    for _ in range(int(3.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    for i, j in enumerate(chain.joints):
        assert abs(data.qpos[i] - ready[i]) < 0.01, j.name


try:
    from dora_mujoco import arm_adapter
    from dora_mujoco.main import MuJoCoSimulator
    HAVE_DORA_MUJOCO = True
except ImportError:  # pragma: no cover
    HAVE_DORA_MUJOCO = False


@pytest.mark.skipif(not (HAVE_MUJOCO and HAVE_DORA_MUJOCO), reason="mujoco and dora_mujoco needed")
@pytest.mark.parametrize("seed", range(4))
def test_dora_mujoco_confirms_a_stop_in_motion(seed):
    """Regression: with kv 40 on every joint, a braked light joint (j4) chattered at +-1.6 rad/s in place, so
    dora-mujoco never confirmed a stop (L2.stop). A joint's kv is now at most effort / velocity."""
    import numpy as np

    from dora_moveit.controller.messages import ChainTarget, Setpoint

    desc = load_arm_description(ARM)
    sim = MuJoCoSimulator(str(XML))
    jmap = arm_adapter.JointMap.load(sim.model, desc, None)
    arm_adapter.fit_damping(sim.model, jmap, desc)
    arm_adapter.set_initial_pose(sim.model, sim.data, jmap, desc, "home")
    core = arm_adapter.make_core(desc)
    clock = [100.0]
    adapter = arm_adapter.MujocoArmAdapter(sim, jmap, core, wall=lambda: clock[0], desc=desc)
    names = tuple(j.name for j in desc.chains[0].joints)
    q_of = lambda: sim.data.qpos[jmap.qpos_index["main"]].copy()  # noqa: E731

    def tick():
        clock[0] += 0.02
        adapter.tick(clock[0])

    tick()
    q0 = q_of()
    delta = np.random.default_rng(seed).uniform(-0.8, 0.8, len(names))
    for k in range(1, 31):  # half of a 1.2 s smooth ramp: moving fast at the stop
        s = k / 60
        q = q0 + delta * s * s * (3 - 2 * s)
        core.on_setpoint(Setpoint(k, 0.1, {"main": ChainTarget(names, tuple(float(x) for x in q))}), clock[0])
        tick()
    assert np.abs(sim.data.qvel[jmap.qvel_index["main"]]).max() > 0.3
    core.on_stop("s1", clock[0])
    for _ in range(100):  # the contract's 2 s
        tick()
        if core.status(clock[0]).stop.state != "issued":
            break
    assert core.status(clock[0]).stop.state == "confirmed"
    at = q_of()
    for _ in range(50):
        tick()
    assert np.abs(q_of() - at).max() < 0.002
