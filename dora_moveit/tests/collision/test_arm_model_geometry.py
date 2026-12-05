"""Arm collision model: frames and sphere strings built from the arm description."""

from pathlib import Path

import numpy as np
import pytest

from dora_moveit.collision_detection import arm_model
from dora_moveit.collision_detection.arm_model import ArmCollisionModel, frame_poses, pose_from_xyz_rpy
from dora_moveit.description.arm import load_arm_description
from dora_moveit.description.legacy import to_robot_config
from dora_moveit.ik_solver.ik_op import NumericalIKSolver

REPO = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO / "examples" / "move_group_demo" / "move_group_demo" / "config"
DUAL = REPO / "examples" / "dual_gen72" / "dual_gen72_demo" / "config" / "dual_gen72.arm.yaml"
REF_ARM = REPO / "dora_moveit" / "tests" / "description" / "fixtures" / "ref_arm.arm.yaml"
SO101 = CONFIG_DIR / "so101.arm.yaml"


def config_of(path):
    return to_robot_config(load_arm_description(path))


def synthetic(transforms, radii, tool=None, margin=0.01):
    attrs = {
        "LINK_TRANSFORMS": [{"xyz": list(x), "rpy": [0.0, 0.0, 0.0]} for x in transforms],
        "COLLISION_GEOMETRY": [("sphere", [r]) for r in radii],
        "COLLISION_MARGIN": margin,
    }
    if tool is not None:
        attrs["EE_OFFSET"] = np.array(tool, dtype=float)
    return type("Cfg", (), attrs)


@pytest.mark.parametrize("path", [CONFIG_DIR / "gen72.arm.yaml", CONFIG_DIR / "ur5e.arm.yaml", SO101, REF_ARM])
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


def test_coincident_frames_merge():
    cfg = synthetic([[0, 0, 0.2], [0, 0, 0], [0, 0, 0.2]], [0.05, 0.05, 0.05, 0.05])
    model = ArmCollisionModel.from_config(cfg)
    by_label = {}
    for s in model.spheres:
        by_label.setdefault(s.label, []).append(s)
    # frames 1 and 2 coincide: link1 produces no string, link1 and link2 share a node
    assert {s.segment for s in by_label["link1"]} == {1}
    assert {s.segment for s in by_label["link2"]} == {1}
    assert {s.segment for s in by_label["base"]} == {0}
    assert {s.segment for s in by_label["link3"]} == {2}
    assert all(s.t == 0.0 for s in by_label["link1"])
    assert {s.segment for s in by_label["link2"]} == {1}
    # link2 string runs frame 2 -> frame 3, so its last sphere belongs to the same segment
    assert max(s.t for s in by_label["link2"]) == 1.0


def test_tool_segment():
    cfg = config_of(SO101)
    model = ArmCollisionModel.from_config(cfg)
    labels = [s.label for s in model.spheres]
    assert "tool" in labels
    assert "link5" not in labels
    q = np.array([0.3, -0.4, 0.5, 0.2, -0.6])
    frames = frame_poses(cfg.LINK_TRANSFORMS, q)
    tool_point = frames[-1][:3, :3] @ cfg.EE_OFFSET + frames[-1][:3, 3]
    centers = model.sphere_centers(q)
    last_tool = max(i for i, lab in enumerate(labels) if lab == "tool")
    assert np.allclose(centers[last_tool], tool_point)
    assert model.spheres[last_tool].segment == max(s.segment for s in model.spheres)
    # link4 string ends at the last joint frame
    link4 = [i for i, lab in enumerate(labels) if lab == "link4"]
    assert np.allclose(centers[link4[-1]], frames[-1][:3, 3])
    assert model.margin == cfg.COLLISION_MARGIN


def test_dual_mount():
    cfg = config_of(DUAL)
    model = ArmCollisionModel.from_config(cfg)
    assert model.num_joints == 14
    centers = model.sphere_centers(np.zeros(14))
    for ci, name in enumerate(cfg.ARM_CHAINS):
        base = [i for i, s in enumerate(model.spheres) if s.chain == ci and s.label == f"{name}/base"]
        assert base, name
        assert np.allclose(centers[base[0]], cfg.ARM_BASE_TRANSFORMS[name]["xyz"])
    only = ArmCollisionModel.from_config(cfg, chains=[cfg.ARM_CHAINS[1]])
    assert only.num_joints == 7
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
