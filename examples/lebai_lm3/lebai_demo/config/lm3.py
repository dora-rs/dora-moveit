"""Six-joint Lebai LM3 configuration from the legacy LM3 example."""

import numpy as np


class LM3Config:
    NUM_JOINTS = 6
    JOINT_LOWER_LIMITS = np.full(NUM_JOINTS, -6.28)
    JOINT_UPPER_LIMITS = np.full(NUM_JOINTS, 6.28)
    JOINT_VELOCITY_LIMITS = np.full(NUM_JOINTS, 3.14)

    # Local Z is the axis of each revolute joint. The legacy targets use the
    # flange (link_6) frame, so the MuJoCo tool marker is only visual.
    LINK_TRANSFORMS = [
        {"xyz": [0, 0, 0.21583], "rpy": [0, 0, 0]},
        {"xyz": [0, 0, 0], "rpy": [np.pi / 2, 0, 0]},
        {"xyz": [-0.28, 0, 0], "rpy": [0, 0, 0]},
        {"xyz": [-0.26, 0, 0.12063], "rpy": [0, 0, 0]},
        {"xyz": [0, -0.09833, 0], "rpy": [np.pi / 2, 0, 0]},
        {"xyz": [0, 0.08343, 0], "rpy": [-np.pi / 2, 0, 0]},
    ]
    COLLISION_GEOMETRY = [
        ("sphere", [0.045]),
        ("sphere", [0.045]),
        ("sphere", [0.040]),
        ("sphere", [0.040]),
        ("sphere", [0.035]),
        ("sphere", [0.035]),
        ("sphere", [0.030]),
    ]
    COLLISION_MARGIN = 0.015
    HOME_CONFIG = np.array([-2.0595, -1.5533, -1.6232, -1.5184, 1.5359, -1.3788])
    SAFE_CONFIG = HOME_CONFIG.copy()
    NAMED_POSES = {"home": HOME_CONFIG, "safe": SAFE_CONFIG}

    @staticmethod
    def get_joint_limits():
        return LM3Config.JOINT_LOWER_LIMITS, LM3Config.JOINT_UPPER_LIMITS

    @staticmethod
    def is_config_valid(joints):
        lower, upper = LM3Config.get_joint_limits()
        return joints.shape == lower.shape and ((lower <= joints) & (joints <= upper)).all()

    @staticmethod
    def clip_to_limits(joints):
        return np.clip(joints, *LM3Config.get_joint_limits())
