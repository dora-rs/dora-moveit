"""
Robot configuration protocol and dynamic loader for dora-moveit.

All robot-specific configuration must satisfy the RobotConfig protocol.
Library operators load the config at startup via load_config(), which reads
either ROBOT_DESCRIPTION (path of an arm description, docs/ARM_DESCRIPTION.md)
or ROBOT_CONFIG_MODULE (a Python module with the user's config class).

Example:
    # In your app's config module (e.g., my_app/config/my_robot.py):
    class MyRobotConfig:
        NUM_JOINTS = 6
        JOINT_LOWER_LIMITS = np.array([...])
        # ... all required attributes

    # In the dora dataflow YAML:
    env:
      ROBOT_CONFIG_MODULE: "my_app.config.my_robot"

    # In library operators (automatic):
    from dora_moveit.config import load_config
    config = load_config()
    print(config.NUM_JOINTS)  # 6
"""

import os
import importlib
from pathlib import Path
import numpy as np
from typing import Dict, List, Tuple, runtime_checkable
from typing import Protocol


@runtime_checkable
class RobotConfig(Protocol):
    """Protocol that all robot configurations must satisfy.

    Library operators access the config through this interface.
    Implement this for your specific robot (GEN72, LM3, UR5, etc.).
    """

    NUM_JOINTS: int
    JOINT_LOWER_LIMITS: np.ndarray
    JOINT_UPPER_LIMITS: np.ndarray
    JOINT_VELOCITY_LIMITS: np.ndarray
    LINK_TRANSFORMS: List[Dict]
    COLLISION_GEOMETRY: List[tuple]
    COLLISION_MARGIN: float
    HOME_CONFIG: np.ndarray
    SAFE_CONFIG: np.ndarray
    NAMED_POSES: Dict[str, np.ndarray]

    @staticmethod
    def get_joint_limits() -> Tuple[np.ndarray, np.ndarray]: ...

    @staticmethod
    def is_config_valid(q: np.ndarray) -> bool: ...

    @staticmethod
    def clip_to_limits(q: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class DualArmConfig(RobotConfig, Protocol):
    """Extended protocol for dual-arm robot configurations.

    Adds per-chain fields on top of the single-arm RobotConfig.
    Single-arm fields (LINK_TRANSFORMS, HOME_CONFIG, etc.) should default
    to the primary arm for backward compatibility.
    """

    ARM_CHAINS: List[str]
    ARM_BASE_TRANSFORMS: Dict[str, Dict]
    LINK_TRANSFORMS_PER_CHAIN: Dict[str, List[Dict]]
    COLLISION_GEOMETRY_PER_CHAIN: Dict[str, List[tuple]]
    HOME_CONFIG_PER_CHAIN: Dict[str, np.ndarray]
    NAMED_POSES_PER_CHAIN: Dict[str, Dict[str, np.ndarray]]


def is_dual_arm(config) -> bool:
    """Check if a robot config supports dual-arm operation."""
    return hasattr(config, 'ARM_CHAINS') and len(getattr(config, 'ARM_CHAINS', [])) > 1


def get_arm_config(config, arm_name: str) -> dict:
    """Extract single-arm view from a dual-arm config.

    Returns a dict with keys: link_transforms, collision_geometry,
    home_config, named_poses, base_transform, joint_lower_limits,
    joint_upper_limits.
    """
    if not is_dual_arm(config):
        return {
            "link_transforms": config.LINK_TRANSFORMS,
            "collision_geometry": config.COLLISION_GEOMETRY,
            "home_config": config.HOME_CONFIG,
            "named_poses": config.NAMED_POSES,
            "base_transform": {"xyz": [0, 0, 0], "rpy": [0, 0, 0]},
            "joint_lower_limits": config.JOINT_LOWER_LIMITS,
            "joint_upper_limits": config.JOINT_UPPER_LIMITS,
        }

    return {
        "link_transforms": config.LINK_TRANSFORMS_PER_CHAIN.get(
            arm_name, config.LINK_TRANSFORMS
        ),
        "collision_geometry": config.COLLISION_GEOMETRY_PER_CHAIN.get(
            arm_name, config.COLLISION_GEOMETRY
        ),
        "home_config": config.HOME_CONFIG_PER_CHAIN.get(
            arm_name, config.HOME_CONFIG
        ),
        "named_poses": config.NAMED_POSES_PER_CHAIN.get(
            arm_name, config.NAMED_POSES
        ),
        "base_transform": config.ARM_BASE_TRANSFORMS.get(
            arm_name, {"xyz": [0, 0, 0], "rpy": [0, 0, 0]}
        ),
        "joint_lower_limits": config.JOINT_LOWER_LIMITS,
        "joint_upper_limits": config.JOINT_UPPER_LIMITS,
    }


# Per-process cache
_cached_config = None

DESCRIPTION_ENV = "ROBOT_DESCRIPTION"


def load_config(env_var: str = "ROBOT_CONFIG_MODULE"):
    """Load robot configuration from an arm description or a config module.

    ROBOT_DESCRIPTION names an arm description file (docs/ARM_DESCRIPTION.md);
    the class built from it has no simulation layout fields. Otherwise the
    config class is read from the module named by ``env_var``. Setting both
    is an error.

    The env var should point to a Python module containing a class whose name
    ends with 'Config' (e.g., 'GEN72Config', 'LM3Config'). The module must
    be importable from the current Python environment (pip install -e).

    Examples:
        ROBOT_CONFIG_MODULE=hunter_arm_demo.config.gen72
        ROBOT_CONFIG_MODULE=lebai_demo.config.lm3

    Caches the result per-process — subsequent calls return the same class.

    Returns:
        The robot config class satisfying RobotConfig protocol.

    Raises:
        RuntimeError: If neither or both are set, or the description or module
            cannot be loaded.
    """
    global _cached_config
    if _cached_config is not None:
        return _cached_config

    description_path = os.environ.get(DESCRIPTION_ENV)
    module_path = os.environ.get(env_var)
    if description_path and module_path:
        raise RuntimeError(
            f"Both {DESCRIPTION_ENV} and {env_var} are set; set only one: "
            f"{DESCRIPTION_ENV} (an arm description file) or {env_var} (a config module)."
        )
    if description_path:
        from dora_moveit.description.arm import load_arm_description
        from dora_moveit.description.legacy import to_robot_config

        try:
            description = load_arm_description(Path(description_path))
        except (OSError, ValueError) as e:
            raise RuntimeError(f"Cannot load arm description {description_path}: {e}") from e
        _cached_config = to_robot_config(description)
        return _cached_config

    if not module_path:
        raise RuntimeError(
            f"Neither {DESCRIPTION_ENV} nor {env_var} is set. "
            f"Set {DESCRIPTION_ENV} to an arm description file "
            f"(e.g., {DESCRIPTION_ENV}=config/my_arm.arm.yaml) or {env_var} to a "
            f"Python module containing your robot config "
            f"(e.g., {env_var}=my_app.config.my_robot)."
        )

    try:
        module = importlib.import_module(module_path)
    except ImportError as e:
        raise RuntimeError(
            f"Cannot import robot config module '{module_path}': {e}. "
            f"Make sure it is installed (pip install -e .) or on PYTHONPATH."
        ) from e

    # Find the Config class in the module
    config_class = None
    for name in dir(module):
        obj = getattr(module, name)
        if (isinstance(obj, type) and name.endswith("Config")
                and name not in ("JointConfig", "DHParams")):
            config_class = obj
            break

    if config_class is None:
        raise RuntimeError(
            f"No class ending with 'Config' found in module '{module_path}'. "
            f"Expected a class like GEN72Config, LM3Config, etc."
        )

    _cached_config = config_class
    return _cached_config
