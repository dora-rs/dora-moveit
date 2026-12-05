"""A Python arm config class for tests of the ROBOT_CONFIG_MODULE path: the values of the reference arm
(``dora_moveit/dora_moveit/conformance/ref_arm_package/arms/ref_arm.arm.yaml``) written out explicitly."""

import numpy as np


class MyArmConfig:
    DESCRIPTION_NAME = "ref_arm"
    NUM_JOINTS = 4
    JOINT_NAMES = ["j1", "j2", "j3", "j4"]
    JOINT_LOWER_LIMITS = np.array([-2.8, -1.5, -2.2, -2.0])
    JOINT_UPPER_LIMITS = np.array([2.8, 2.0, 1.2, 2.6])
    JOINT_VELOCITY_LIMITS = np.array([2.0, 1.5, 2.5, 3.0])
    LINK_TRANSFORMS = [
        {"xyz": [0.0, 0.0, 0.15], "rpy": [0.0, 0.0, 0.0]},
        {"xyz": [0.0, 0.0, 0.05], "rpy": [-1.5708, 0.0, 0.0]},
        {"xyz": [0.0, -0.25, 0.0], "rpy": [0.0, 0.0, 0.0]},
        {"xyz": [0.0, -0.2, 0.0], "rpy": [1.5708, 0.0, 0.0]},
    ]
    COLLISION_GEOMETRY = [("sphere", [0.06]), ("sphere", [0.05]), ("sphere", [0.04]), ("sphere", [0.04]),
                          ("sphere", [0.03])]
    COLLISION_MARGIN = 0.015
    EE_OFFSET = np.array([0.0, 0.0, 0.08])
    HOME_CONFIG = np.array([0.3, -0.4, 0.6, 0.0])
    SAFE_CONFIG = np.array([0.3, -0.4, 0.6, 0.0])
    NAMED_POSES = {
        "home": np.array([0.3, -0.4, 0.6, 0.0]),
        "ready": np.array([0.0, 0.5, -0.5, 1.0]),
        "safe": np.array([0.3, -0.4, 0.6, 0.0]),
    }

    @staticmethod
    def get_joint_limits():
        return MyArmConfig.JOINT_LOWER_LIMITS, MyArmConfig.JOINT_UPPER_LIMITS

    @staticmethod
    def is_config_valid(q):
        lower, upper = MyArmConfig.get_joint_limits()
        return bool(np.shape(q) == lower.shape and np.all(q >= lower) and np.all(q <= upper))

    @staticmethod
    def clip_to_limits(q):
        return np.clip(q, *MyArmConfig.get_joint_limits())
