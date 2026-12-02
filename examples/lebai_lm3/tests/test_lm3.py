import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from dora_moveit.ik_solver.advanced_ik_solver import ForwardKinematics


def test_mujoco_model_matches_planning_kinematics():
    mujoco = pytest.importorskip("mujoco")
    from lebai_demo.config.lm3 import LM3Config

    model_path = Path(__file__).resolve().parents[1] / "models" / "lm3.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    assert model.nq == model.nu == 6
    mujoco.mj_resetDataKeyframe(model, data, 0)
    np.testing.assert_allclose(data.qpos, LM3Config.HOME_CONFIG)
    np.testing.assert_allclose(data.ctrl, LM3Config.HOME_CONFIG)

    kinematics = ForwardKinematics(LM3Config)
    for joints in (np.zeros(6), LM3Config.HOME_CONFIG):
        data.qpos[:] = joints
        mujoco.mj_forward(model, data)
        position, rotation = kinematics.compute_fk(joints)
        np.testing.assert_allclose(data.body("link_6").xpos, position, atol=1e-6)
        np.testing.assert_allclose(data.body("link_6").xmat.reshape(3, 3), rotation, atol=1e-6)


class RecordingNode:
    def __init__(self, trajectory):
        self.trajectory = pa.array(trajectory, type=pa.float32())
        self.outputs = []

    def __iter__(self):
        yield {"type": "INPUT", "id": "trajectory", "value": self.trajectory}
        yield {"type": "STOP"}

    def send_output(self, name, value):
        self.outputs.append((name, value))


class FakeArm:
    def __init__(self, reject=False):
        self.reject = reject
        self.position = [0.0] * 6
        self.moves = []
        self.waited_for = []

    def get_kin_data(self):
        return {"actual_joint_pose": self.position}

    def movej(self, position, a, v, t, r):
        self.moves.append(position)
        if self.reject:
            raise RuntimeError("controller rejected waypoint")
        self.position = position
        return len(self.moves)

    def wait_move(self, move_id):
        self.waited_for.append(move_id)


@pytest.mark.parametrize(
    ("trajectory", "reject", "success", "moves"),
    [([0.0] * 6 + [0.25] * 6, False, True, 2),
     ([0.0] * 6 + [float("nan")] * 6, False, False, 0),
     ([0.0] * 6 + [7.0] * 6, False, False, 0),
     ([0.0] * 7, False, False, 0),
     ([0.0] * 6 + [0.25] * 6, True, False, 1)],
)
def test_sdk_driver_reports_one_terminal_result(trajectory, reject, success, moves):
    from lebai_demo.nodes.sdk_driver import run

    node = RecordingNode(trajectory)
    arm = FakeArm(reject)
    run(node, arm, acceleration=0.6, velocity=0.3)

    results = [json.loads(bytes(value.to_pylist())) for name, value in node.outputs
               if name == "execution_status"]
    assert len(results) == 1
    assert results[0]["execution_count"] == 1
    assert results[0]["is_executing"] is False
    assert results[0]["success"] is success
    assert len(arm.moves) == moves
    if success:
        assert arm.waited_for == [1, 2]
        assert node.outputs[-2][1].to_pylist() == [0.25] * 6
