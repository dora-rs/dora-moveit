"""Arm collision model: frames and sphere strings built from the arm description."""

from pathlib import Path

import numpy as np
import pytest

from dora_moveit.collision_detection import arm_model
from dora_moveit.collision_detection.arm_model import ArmCollisionModel, frame_poses, pose_from_xyz_rpy
from dora_moveit.description.arm import load_arm_description, parse_arm_description
from dora_moveit.description.legacy import to_robot_config
from dora_moveit.ik_solver.ik_op import NumericalIKSolver
from ..conftest import DUAL_DESCRIPTION, REF_ARM_DESCRIPTION

REPO = Path(__file__).resolve().parents[3]
REF_ARM = REPO / "dora_moveit" / "tests" / "description" / "fixtures" / "ref_arm.arm.yaml"


def chain_description(origins, radii, tool=None, axes=None, limit=2.5):
    """A one-chain arm description (made-up values): joint i at ``origins[i] = (xyz, rpy)``."""
    joints = []
    for i, (xyz, rpy) in enumerate(origins):
        joint = {"name": f"j{i + 1}", "type": "revolute", "lower": -limit, "upper": limit, "velocity": 1.0,
                 "origin": {"xyz": list(xyz), "rpy": list(rpy)}}
        if axes is not None:
            joint["axis"] = list(axes[i])
        joints.append(joint)
    links = ["base"] + [f"link{i}" for i in range(1, len(origins) + 1)]
    chain = {
        "mount": {"parent": "world", "xyz": [0, 0, 0], "rpy": [0, 0, 0]},
        "joints": joints,
        "collision": [{"link": links[i], "shape": "sphere", "size": [r]} for i, r in enumerate(radii)],
        "named_poses": {"home": [0.0] * len(origins)},
    }
    if tool is not None:
        chain["tool"] = {"xyz": list(tool)}
    return {"format": "arm_description", "version": "1.0", "name": "arm", "collision_margin": 0.01,
            "chains": {"main": chain}}


# six joints with tilted frames and a tool; five joints about tilted axes, no tool
TILTED_ORIGINS = [
    ([0, 0, 0.12], [0, 0, 0]), ([0, 0.03, 0.05], [-1.2, 0, 0.3]), ([0.22, 0, 0], [0, 0.4, 0]),
    ([0.18, -0.02, 0], [0.7, 0, 0]), ([0, 0.06, 0.04], [0, -0.9, 0.5]), ([0, 0, 0.07], [1.1, 0, 0])]
TILTED_WITH_TOOL = chain_description(TILTED_ORIGINS, [0.05, 0.05, 0.04, 0.04, 0.03, 0.03, 0.02], tool=[0.01, 0, 0.09])
TILTED_AXES = chain_description(
    [([0, 0, 0.1], [0, 0, 0]), ([0, 0, 0.05], [0, 0, 0]), ([0.2, 0, 0], [0, 0.3, 0]),
     ([0.15, 0, 0.02], [0, 0, 0]), ([0, 0.05, 0], [0.2, 0, 0])],
    [0.05, 0.04, 0.04, 0.03, 0.03],
    axes=[[0, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0], [0.6, 0, 0.8]])


def config_of(source):
    """``source`` is a description file or a description mapping."""
    if isinstance(source, dict):
        return to_robot_config(parse_arm_description(source))
    return to_robot_config(load_arm_description(source))


def synthetic(transforms, radii, tool=None, margin=0.01):
    attrs = {
        "LINK_TRANSFORMS": [{"xyz": list(x), "rpy": [0.0, 0.0, 0.0]} for x in transforms],
        "COLLISION_GEOMETRY": [("sphere", [r]) for r in radii],
        "COLLISION_MARGIN": margin,
    }
    if tool is not None:
        attrs["EE_OFFSET"] = np.array(tool, dtype=float)
    return type("Cfg", (), attrs)


@pytest.mark.parametrize("path", [TILTED_WITH_TOOL, TILTED_AXES, REF_ARM_DESCRIPTION, REF_ARM])
def test_fk_matches_ik_solver(path):
    cfg = config_of(path)
    n = len(cfg.LINK_TRANSFORMS)
    solver = NumericalIKSolver(num_joints=n, config=cfg)
    ee = getattr(cfg, "EE_OFFSET", None)
    rng = np.random.default_rng(1234)
    for _ in range(20):
        q = rng.uniform(cfg.JOINT_LOWER_LIMITS, cfg.JOINT_UPPER_LIMITS)
        frames = frame_poses(cfg.LINK_TRANSFORMS, q)
        assert frames.shape == (n + 1, 4, 4)
        end = frames[-1]
        point = end[:3, 3] if ee is None else end[:3, :3] @ ee + end[:3, 3]
        # The solver's forward kinematics ends at the tool point when EE_OFFSET is set.
        assert np.linalg.norm(point - solver.forward_kinematics(q)[0]) < 1e-9


def test_pose_from_xyz_rpy_and_base():
    T = pose_from_xyz_rpy([1, 2, 3], [0, 0, np.pi / 2])
    assert np.allclose(T[:3, :3] @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(T[:3, 3], [1, 2, 3])
    frames = frame_poses([{"xyz": [1, 0, 0], "rpy": [0, 0, 0]}], np.array([0.0]), base=T)
    assert np.allclose(frames[0], T)
    assert np.allclose(frames[1][:3, 3], [1, 3, 3])


def test_spheres_cover_long_link():
    cfg = synthetic([[0, 0, 0], [0.4, 0, 0]], [0.05, 0.05, 0.05])
    model = ArmCollisionModel.from_config(cfg)
    centers = model.sphere_centers(np.zeros(2))
    idx = [i for i, s in enumerate(model.spheres) if s.label == "link1"]
    # frame 1 is at the origin (first joint has no offset); link1 runs from frame 1 to frame 2 at x = 0.4
    pts = centers[idx]
    assert np.allclose(pts[0], [0, 0, 0]) and np.allclose(pts[-1], [0.4, 0, 0])
    assert np.all(np.linalg.norm(np.diff(pts, axis=0), axis=1) <= 0.05 + 1e-12)
    assert len(idx) == 9


def spheres_by_label(model):
    by_label = {}
    for s in model.spheres:
        by_label.setdefault(s.label, []).append(s)
    return by_label


# an offset up to the smaller end radius merges the two frames; 0.05 is exactly the radius of both ends
@pytest.mark.parametrize("offset", [0.0, 0.05])
def test_coincident_frames_merge(offset):
    cfg = synthetic([[0, 0, 0.2], [0, 0, offset], [0, 0, 0.2]], [0.05, 0.05, 0.05, 0.05])
    model = ArmCollisionModel.from_config(cfg)
    by_label = spheres_by_label(model)
    # frames 1 and 2 coincide (or lie within a sphere radius): link1 produces no string, link1 and link2 share a node
    assert {s.segment for s in by_label["link1"]} == {1}
    assert {s.segment for s in by_label["link2"]} == {1}
    assert {s.segment for s in by_label["base"]} == {0}
    assert {s.segment for s in by_label["link3"]} == {2}
    assert all(s.t == 0.0 for s in by_label["link1"])
    assert {s.segment for s in by_label["link2"]} == {1}
    # link2 string runs frame 2 -> frame 3, so its last sphere belongs to the same segment
    assert max(s.t for s in by_label["link2"]) == 1.0


def test_offset_above_radius_does_not_merge():
    cfg = synthetic([[0, 0, 0.2], [0, 0, 0.0501], [0, 0, 0.2]], [0.05, 0.05, 0.05, 0.05])
    by_label = spheres_by_label(ArmCollisionModel.from_config(cfg))
    # just beyond the radius link1 gets its own string and segment, and link2 / link3 move up by one
    assert {s.segment for s in by_label["base"]} == {0}
    assert {s.segment for s in by_label["link1"]} == {1}
    assert len(by_label["link1"]) > 1 and max(s.t for s in by_label["link1"]) == 1.0
    assert {s.segment for s in by_label["link2"]} == {2}
    assert {s.segment for s in by_label["link3"]} == {3}


def test_tool_segment():
    cfg = config_of(REF_ARM_DESCRIPTION)
    model = ArmCollisionModel.from_config(cfg)
    labels = [s.label for s in model.spheres]
    # one entry per link, the last link (link4) a single sphere at the last joint frame, then the tool string
    assert list(dict.fromkeys(labels)) == ["base", "link1", "link2", "link3", "link4", "tool"]
    q = np.array([0.3, -0.4, 0.5, -0.6])
    frames = frame_poses(cfg.LINK_TRANSFORMS, q)
    tool_point = frames[-1][:3, :3] @ cfg.EE_OFFSET + frames[-1][:3, 3]
    centers = model.sphere_centers(q)
    last_tool = max(i for i, lab in enumerate(labels) if lab == "tool")
    assert np.allclose(centers[last_tool], tool_point)
    assert model.spheres[last_tool].segment == max(s.segment for s in model.spheres)
    # the link3 string ends at the last joint frame, where link4's sphere and the tool string start
    link3 = [i for i, lab in enumerate(labels) if lab == "link3"]
    assert np.allclose(centers[link3[-1]], frames[-1][:3, 3])
    link4 = [i for i, lab in enumerate(labels) if lab == "link4"]
    first_tool = labels.index("tool")
    assert len(link4) == 1 and np.allclose(centers[link4[0]], frames[-1][:3, 3])
    assert np.allclose(centers[first_tool], frames[-1][:3, 3])
    assert model.margin == cfg.COLLISION_MARGIN

    # one collision entry fewer than frames: the last link has no geometry, the tool string takes the last radius
    radii = [0.05, 0.05, 0.04, 0.04, 0.03, 0.025]
    n = len(TILTED_ORIGINS)
    cfg = config_of(chain_description(TILTED_ORIGINS, radii, tool=[0.01, 0, 0.09]))
    model = ArmCollisionModel.from_config(cfg)
    labels = [s.label for s in model.spheres]
    assert f"link{n}" not in labels and "tool" in labels
    q = np.array([0.4, -0.3, 0.6, 0.2, -0.5, 0.8])
    frames = frame_poses(cfg.LINK_TRANSFORMS, q)
    centers = model.sphere_centers(q)
    before = [i for i, lab in enumerate(labels) if lab == f"link{n - 1}"]
    assert np.allclose(centers[before[-1]], frames[-1][:3, 3])
    tool = [i for i, lab in enumerate(labels) if lab == "tool"]
    assert np.allclose(model.radii[tool], radii[-1])
    assert np.allclose(centers[tool[0]], frames[-1][:3, 3])
    assert np.allclose(centers[tool[-1]], frames[-1][:3, :3] @ cfg.EE_OFFSET + frames[-1][:3, 3])


def test_dual_mount():
    cfg = config_of(DUAL_DESCRIPTION)
    model = ArmCollisionModel.from_config(cfg)
    assert model.num_joints == 8
    centers = model.sphere_centers(np.zeros(8))
    for ci, name in enumerate(cfg.ARM_CHAINS):
        base = [i for i, s in enumerate(model.spheres) if s.chain == ci and s.label == f"{name}/base"]
        assert base, name
        assert np.allclose(centers[base[0]], cfg.ARM_BASE_TRANSFORMS[name]["xyz"])
    only = ArmCollisionModel.from_config(cfg, chains=[cfg.ARM_CHAINS[1]])
    assert only.num_joints == 4
    assert all(s.label.startswith(cfg.ARM_CHAINS[1] + "/") for s in only.spheres)


def test_old_config_cylinder_bounding_sphere(capsys):
    arm_model._warned_shapes.clear()
    cfg = synthetic([[0, 0, 0.3]], [0.05, 0.05])
    cfg.COLLISION_GEOMETRY = [("sphere", [0.05]), ("cylinder", [0.03, 0.2])]
    model = ArmCollisionModel.from_config(cfg)
    assert np.isclose(model.radii[-1], np.sqrt(0.03**2 + 0.1**2))
    ArmCollisionModel.from_config(cfg)
    out = capsys.readouterr()
    assert (out.out + out.err).count("cylinder") == 1
