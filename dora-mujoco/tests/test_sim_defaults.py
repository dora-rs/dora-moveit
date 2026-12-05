"""Neutral simulator defaults: no robot-specific start pose, no robot-specific body name."""
import mujoco
import numpy as np


def _six_joint_xml() -> str:
    bodies = ""
    actuators = ""
    for i in range(6):
        bodies += (
            f'<body name="l{i}" pos="0 0 0.1"><joint name="j{i}" type="hinge" axis="0 1 0"/>'
            f'<geom type="capsule" size="0.01" fromto="0 0 0 0 0 0.1" mass="0.1"/>'
        )
        actuators += f'<position name="a{i}" joint="j{i}" kp="10"/>'
    bodies += "</body>" * 6
    return (
        '<mujoco><worldbody>'
        '<body name="mobile_base"><geom type="box" size="0.1 0.1 0.05" mass="1"/>'
        f"{bodies}</body></worldbody><actuator>{actuators}</actuator></mujoco>"
    )


def _two_body_xml() -> str:
    return (
        '<mujoco><worldbody>'
        '<body name="mobile_base"><geom type="box" size="0.1 0.1 0.05"/></body>'
        '<body name="platform" pos="1 0 0"><geom type="box" size="0.1 0.1 0.05"/></body>'
        "</worldbody></mujoco>"
    )


def test_six_actuators_without_keyframe_start_at_zero(tmp_path, monkeypatch):
    from dora_mujoco.main import MuJoCoSimulator

    monkeypatch.delenv("MODEL_NAME", raising=False)
    path = tmp_path / "six.xml"
    path.write_text(_six_joint_xml())
    sim = MuJoCoSimulator(str(path))
    assert sim.model.nu == 6 and sim.model.nkey == 0
    assert np.all(sim.data.qpos[:6] == 0.0)
    assert np.all(sim.data.ctrl[:6] == 0.0)


def test_imu_body_without_env_uses_base_name(monkeypatch):
    from dora_mujoco.main import IMUSensor

    monkeypatch.delenv("ROBOT_BODY_NAME", raising=False)
    model = mujoco.MjModel.from_xml_string(_two_body_xml())
    sensor = IMUSensor(model, mujoco.MjData(model))
    assert sensor.body_id == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mobile_base")


def test_imu_body_from_env(monkeypatch):
    from dora_mujoco.main import IMUSensor

    monkeypatch.setenv("ROBOT_BODY_NAME", "platform")
    model = mujoco.MjModel.from_xml_string(_two_body_xml())
    sensor = IMUSensor(model, mujoco.MjData(model))
    assert sensor.body_id == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "platform")
