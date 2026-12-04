import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "tools" / "conformance" / "ref_arm_package"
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
