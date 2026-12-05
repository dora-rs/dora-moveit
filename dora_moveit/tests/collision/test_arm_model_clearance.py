"""Signed clearance between the arm's spheres and scene objects."""

from pathlib import Path
from dora_moveit.conformance import REF_ARM_PACKAGE

import numpy as np
import pytest

from dora_moveit.collision_detection.arm_model import ArmCollisionModel
from dora_moveit.collision_detection.collision_lib import create_box, create_cylinder, create_sphere
from dora_moveit.description.arm import load_arm_description
from dora_moveit.description.legacy import to_robot_config

REPO = Path(__file__).resolve().parents[3]
REF_ARM = REF_ARM_PACKAGE / "arms" / "ref_arm.arm.yaml"


@pytest.fixture(scope="module")
def model():
    return ArmCollisionModel.from_config(to_robot_config(load_arm_description(REF_ARM)))


@pytest.fixture
def q(model):
    return np.full(model.num_joints, 0.3)


def label(model, i):
    return model.spheres[i].label


def test_no_objects_is_none(model, q):
    assert model.env_clearance(q, []) == (None, None, None)


def test_box_outside(model, q):
    c = model.sphere_centers(q)
    i = 0
    # a box whose +x face is 0.10 m beyond sphere i's surface, spanning y/z widely
    face_x = c[i, 0] - model.radii[i] - 0.10
    size = np.array([0.2, 4.0, 4.0])
    box = create_box("wall", np.array([face_x - size[0] / 2, c[i, 1], c[i, 2]]), size)
    d, lab, name = model.env_clearance(q, [box])
    expected = np.min(np.linalg.norm(c - np.clip(c, box.get_position() - size / 2, box.get_position() + size / 2), axis=1) - model.radii)
    assert abs(d - expected) < 1e-9
    assert name == "wall"
    assert d <= 0.10 + 1e-9


def _box_signed(p, centre, size):
    lo, hi = centre - size / 2, centre + size / 2
    if np.all(p >= lo) and np.all(p <= hi):
        return -min(np.min(p - lo), np.min(hi - p))
    return float(np.linalg.norm(p - np.clip(p, lo, hi)))


def _cyl_signed(p, base, radius, height):
    radial = float(np.hypot(p[0] - base[0], p[1] - base[1]))
    axial = float(p[2] - base[2])
    if radial <= radius and 0.0 <= axial <= height:
        return -min(radius - radial, axial, height - axial)
    return float(np.hypot(max(radial - radius, 0.0), max(-axial, axial - height, 0.0)))


def test_box_penetrating(model, q):
    c = model.sphere_centers(q)
    i = 0
    size = np.array([1.0, 1.0, 1.0])
    pos = c[i] + np.array([0.1, 0.0, 0.0])
    box = create_box("blob", pos, size)
    d, lab, name = model.env_clearance(q, [box])
    expected = min(_box_signed(c[k], pos, size) - model.radii[k] for k in range(len(c)))
    assert d < 0
    assert abs(d - expected) < 1e-9
    assert name == "blob"
    assert lab in {label(model, k) for k in range(len(model.radii))}


def test_box_exact_single_sphere(model, q):
    c = model.sphere_centers(q)
    # box placed beyond the sphere with the smallest x, at a known gap
    i = int(np.argmin(c[:, 0]))
    size = np.array([0.2, 0.2, 0.2])
    pos = c[i] + np.array([-(model.radii[i] + 0.10 + 0.1), 0.0, 0.0])
    box = create_box("b", pos, size)
    d, lab, name = model.env_clearance(q, [box])
    assert abs(d - 0.10) < 1e-9
    assert lab == label(model, i)


def test_sphere_outside(model, q):
    c = model.sphere_centers(q)
    i = int(np.argmin(c[:, 0]))
    r = 0.05
    obj = create_sphere("ball", c[i] + np.array([-(model.radii[i] + r + 0.10), 0.0, 0.0]), r)
    d, lab, name = model.env_clearance(q, [obj])
    assert abs(d - 0.10) < 1e-9
    assert (lab, name) == (label(model, i), "ball")


def test_sphere_penetrating(model, q):
    c = model.sphere_centers(q)
    r = 0.05
    obj = create_sphere("ball", c[0] + np.array([0.01, 0.0, 0.0]), r)
    d, lab, name = model.env_clearance(q, [obj])
    assert abs(d - (0.01 - model.radii[0] - r)) < 1e-9
    assert (lab, name) == (label(model, 0), "ball")


def _cyl_around(c, dx, dz, radius=0.05, height=0.2):
    """Cylinder whose axis is dx (horizontal) from point c, with c at height offset dz above its base."""
    return create_cylinder("cyl", np.array([c[0] + dx, c[1], c[2] - dz]), radius, height)


def test_cylinder_radial(model, q):
    c = model.sphere_centers(q)
    i = int(np.argmin(c[:, 0]))
    radius = 0.05
    cyl = _cyl_around(c[i], -(radius + model.radii[i] + 0.10), 0.1, radius)
    d, lab, name = model.env_clearance(q, [cyl])
    assert abs(d - 0.10) < 1e-9
    assert (lab, name) == (label(model, i), "cyl")


def test_cylinder_axial(model, q):
    c = model.sphere_centers(q)
    i = int(np.argmin(c[:, 2]))
    height = 0.2
    # lowest sphere; top face 0.10 m below the sphere surface, sphere centred over the axis
    cyl = create_cylinder("cyl", np.array([c[i, 0], c[i, 1], c[i, 2] - model.radii[i] - 0.10 - height]), 0.05, height)
    d, lab, name = model.env_clearance(q, [cyl])
    assert abs(d - 0.10) < 1e-9
    assert (lab, name) == (label(model, i), "cyl")


def test_cylinder_penetrating(model, q):
    c = model.sphere_centers(q)
    i = 0
    radius, height = 0.5, 1.0
    # centre of sphere i is inside, 0.02 above the base, so the nearest surface is the base
    cyl = create_cylinder("cyl", np.array([c[i, 0], c[i, 1], c[i, 2] - 0.02]), radius, height)
    d, lab, name = model.env_clearance(q, [cyl])
    base = np.array([c[i, 0], c[i, 1], c[i, 2] - 0.02])
    expected = min(_cyl_signed(c[k], base, radius, height) - model.radii[k] for k in range(len(c)))
    assert d < 0
    assert abs(d - expected) < 1e-9
    assert name == "cyl"


def test_cylinder_corner(model, q):
    c = model.sphere_centers(q)
    i = int(np.argmin(c[:, 2]))
    radius, height = 0.05, 0.2
    # sphere centre 0.03 radially and 0.04 axially off the rim: distance 0.05 to the rim
    cyl = create_cylinder("cyl", np.array([c[i, 0] - radius - 0.03, c[i, 1], c[i, 2] - 0.04 - height]), radius, height)
    d, _, _ = model.env_clearance(q, [cyl])
    assert d <= 0.05 - model.radii[i] + 1e-9


def test_padding_enlarges_object(model, q):
    c = model.sphere_centers(q)
    i = int(np.argmin(c[:, 0]))
    obj = create_sphere("ball", c[i] + np.array([-(model.radii[i] + 0.15), 0.0, 0.0]), 0.05, padding=0.02)
    d, _, _ = model.env_clearance(q, [obj])
    assert abs(d - (0.15 - 0.05 - 0.02)) < 1e-9


def test_consistent_with_env_hits(model):
    rng = np.random.default_rng(7)
    checked = 0
    for _ in range(200):
        q = rng.uniform(model._lower, model._upper)
        c = model.sphere_centers(q)
        objs = [
            create_box(f"b{k}", c[rng.integers(len(c))] + rng.uniform(-0.3, 0.3, 3), rng.uniform(0.02, 0.4, 3))
            for k in range(3)
        ]
        d = model.env_clearance(q, objs)[0]
        if abs(d - model.margin) < 1e-9:
            continue
        assert (d < model.margin) == bool(model.env_collisions(q, objs))
        checked += 1
    assert checked > 150
