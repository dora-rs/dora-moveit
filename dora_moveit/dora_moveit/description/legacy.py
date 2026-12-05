"""Bridge between arm descriptions and the existing RobotConfig classes.

``to_robot_config`` turns a description into a class the current operators accept (RobotConfig, or
DualArmConfig for several chains). ``from_config_class`` turns an existing config class into description data;
it is how a description is written from a user's own config module or package. Simulation layout fields (ARM_QPOS_START,
NUM_ACTUATORS, ARM_ACTUATOR_START, ARM_QPOS_START_PER_CHAIN) are not part of a description and are dropped.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from dora_moveit.description.arm import ArmDescription, Chain
from dora_moveit.description.versions import format_version, load_versions


def _floats(values) -> List[float]:
    return [float(v) for v in values]


def _link_transform(joint) -> Dict[str, Any]:
    tf: Dict[str, Any] = {"xyz": list(joint.origin_xyz), "rpy": list(joint.origin_rpy)}
    if joint.axis is not None:
        tf["axis"] = list(joint.axis)
    return tf


def _chain_attrs(chain: Chain) -> Dict[str, Any]:
    return {
        "link_transforms": [_link_transform(j) for j in chain.joints],
        "collision": [(c.shape, list(c.size)) for c in chain.collision],
        "home": np.array(chain.named_poses["home"], dtype=float),
        "poses": {k: np.array(v, dtype=float) for k, v in chain.named_poses.items()},
    }


def to_robot_config(desc: ArmDescription) -> type:
    """A class satisfying RobotConfig (one chain) or DualArmConfig (several chains), plus JOINT_NAMES."""
    first = desc.chains[0]
    lower = np.array([j.lower for j in first.joints], dtype=float)
    upper = np.array([j.upper for j in first.joints], dtype=float)
    main = _chain_attrs(first)

    attrs: Dict[str, Any] = {
        "DESCRIPTION_NAME": desc.name,
        "NUM_JOINTS": len(first.joints),
        "JOINT_NAMES": [j.name for j in first.joints],
        "JOINT_LOWER_LIMITS": lower,
        "JOINT_UPPER_LIMITS": upper,
        "JOINT_VELOCITY_LIMITS": np.array([j.velocity for j in first.joints], dtype=float),
        "LINK_TRANSFORMS": main["link_transforms"],
        "COLLISION_GEOMETRY": main["collision"],
        "COLLISION_MARGIN": desc.collision_margin,
        "HOME_CONFIG": main["home"],
        "SAFE_CONFIG": main["poses"]["safe"],
        "NAMED_POSES": main["poses"],
        "get_joint_limits": staticmethod(lambda: (lower, upper)),
        "is_config_valid": staticmethod(
            lambda q: bool(np.shape(q) == lower.shape and np.all(q >= lower) and np.all(q <= upper))
        ),
        "clip_to_limits": staticmethod(lambda q: np.clip(q, lower, upper)),
    }
    if first.tool_xyz is not None:
        attrs["EE_OFFSET"] = np.array(first.tool_xyz, dtype=float)

    if len(desc.chains) > 1:
        per = {c.name: _chain_attrs(c) for c in desc.chains}
        attrs.update(
            ARM_CHAINS=[c.name for c in desc.chains],
            ARM_BASE_TRANSFORMS={c.name: {"xyz": list(c.mount_xyz), "rpy": list(c.mount_rpy)} for c in desc.chains},
            LINK_TRANSFORMS_PER_CHAIN={k: v["link_transforms"] for k, v in per.items()},
            COLLISION_GEOMETRY_PER_CHAIN={k: v["collision"] for k, v in per.items()},
            HOME_CONFIG_PER_CHAIN={k: v["home"] for k, v in per.items()},
            NAMED_POSES_PER_CHAIN={k: v["poses"] for k, v in per.items()},
        )
    return type("ArmDescriptionConfig", (), attrs)


def _joint_names(cls: type) -> List[str]:
    configs = getattr(cls, "JOINT_CONFIGS", None)
    if configs:
        return [j.name for j in configs]
    return [f"joint{i + 1}" for i in range(cls.NUM_JOINTS)]


def _chain_dict(cls: type, transforms, collision, poses, mount) -> Dict[str, Any]:
    names = _joint_names(cls)
    effort = getattr(cls, "JOINT_EFFORT_LIMITS", None)
    accel = getattr(cls, "MAX_ACCELERATION", None)
    joints = []
    for i, name in enumerate(names):
        joint = {
            "name": name,
            "type": "revolute",
            "lower": float(cls.JOINT_LOWER_LIMITS[i]),
            "upper": float(cls.JOINT_UPPER_LIMITS[i]),
            "velocity": float(cls.JOINT_VELOCITY_LIMITS[i]),
        }
        if effort is not None:
            joint["effort"] = float(effort[i])
        if accel is not None:
            joint["acceleration"] = float(accel[i])
        if "axis" in transforms[i]:
            joint["axis"] = _floats(transforms[i]["axis"])
        joint["origin"] = {"xyz": _floats(transforms[i]["xyz"]), "rpy": _floats(transforms[i]["rpy"])}
        joints.append(joint)
    chain = {
        "mount": {"parent": "world", "xyz": _floats(mount["xyz"]), "rpy": _floats(mount["rpy"])},
        "joints": joints,
        "collision": [
            {"link": "base" if i == 0 else f"link{i}", "shape": shape, "size": _floats(size)}
            for i, (shape, size) in enumerate(collision)
        ],
    }
    if getattr(cls, "EE_OFFSET", None) is not None:
        chain["tool"] = {"xyz": _floats(cls.EE_OFFSET)}
    chain["named_poses"] = {k: _floats(v) for k, v in poses.items()}
    return chain


def from_config_class(cls: type, name: str) -> Dict[str, Any]:
    """Description data (a dict ``parse_arm_description`` accepts) for an existing RobotConfig class."""
    zero = {"xyz": [0, 0, 0], "rpy": [0, 0, 0]}
    if len(getattr(cls, "ARM_CHAINS", [])) > 1:
        chains = {
            c: _chain_dict(
                cls,
                cls.LINK_TRANSFORMS_PER_CHAIN.get(c, cls.LINK_TRANSFORMS),
                cls.COLLISION_GEOMETRY_PER_CHAIN.get(c, cls.COLLISION_GEOMETRY),
                cls.NAMED_POSES_PER_CHAIN.get(c, cls.NAMED_POSES),
                cls.ARM_BASE_TRANSFORMS.get(c, zero),
            )
            for c in cls.ARM_CHAINS
        }
    else:
        chains = {"main": _chain_dict(cls, cls.LINK_TRANSFORMS, cls.COLLISION_GEOMETRY, cls.NAMED_POSES, zero)}
    return {
        "format": "arm_description",
        "version": format_version(load_versions()["arm_description"].version),
        "name": name,
        "collision_margin": float(cls.COLLISION_MARGIN),
        "chains": chains,
    }
