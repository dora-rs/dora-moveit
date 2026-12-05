"""Arm collision model queries: scene objects, self-collision, always-overlapping pairs."""

from pathlib import Path

import numpy as np
import pytest

from dora_moveit.collision_detection.arm_model import ArmCollisionModel
from dora_moveit.collision_detection.collision_lib import (
    CollisionChecker,
    create_box,
    create_cylinder,
    create_sphere,
)
from dora_moveit.description.arm import load_arm_description
from dora_moveit.description.legacy import to_robot_config
from ..conftest import DUAL_DESCRIPTION, REF_ARM_DESCRIPTION

REPO = Path(__file__).resolve().parents[3]

PATHS = [
    REPO / "dora_moveit" / "tests" / "description" / "fixtures" / "ref_arm.arm.yaml",
    REF_ARM_DESCRIPTION,
    DUAL_DESCRIPTION,
]
IDS = [p.parent.parent.name + "/" + p.name for p in PATHS]


def config_of(path):
    return to_robot_config(load_arm_description(path))


def chain_poses(cfg):
    """Named poses as full joint vectors: per chain poses concatenated; only names every chain has."""
    chains = getattr(cfg, "ARM_CHAINS", None)
    if not chains:
        return {k: np.asarray(v, dtype=float) for k, v in cfg.NAMED_POSES.items()}
    per = cfg.NAMED_POSES_PER_CHAIN
    names = set.intersection(*(set(per[c]) for c in chains))
    return {k: np.concatenate([np.asarray(per[c][k], dtype=float) for c in chains]) for k in sorted(names)}


def random_poses(model, cfg, count, seed):
    rng = np.random.default_rng(seed)
    lower, upper = model._lower, model._upper
    return rng.uniform(lower, upper, size=(count, model.num_joints))


def synthetic(transforms, radii, margin=0.01):
    attrs = {
        "LINK_TRANSFORMS": [{"xyz": list(x), "rpy": [0.0, 0.0, 0.0]} for x in transforms],
        "COLLISION_GEOMETRY": [("sphere", [r]) for r in radii],
        "COLLISION_MARGIN": margin,
    }
    return type("Cfg", (), attrs)


def test_env_matches_collision_lib():
    cfg = synthetic([[0, 0, 0.1], [0.3, 0.1, 0.0], [0.0, 0.2, 0.2]], [0.04, 0.05, 0.03, 0.06])
    cfg.COLLISION_MARGIN = 0.0
    model = ArmCollisionModel.from_config(cfg)
    checker = CollisionChecker()
    checker.collision_margin = 0.0
    rng = np.random.default_rng(7)
    q = np.array([0.4, -0.3, 0.7])
    centers = model.sphere_centers(q)
    hits = 0
    for k in range(1000):
        which = k % 3
        pos = rng.uniform(-0.5, 0.5, 3)
        pad = float(rng.choice([0.0, 0.01]))
        if which == 0:
            obj = create_sphere(f"s{k}", pos, rng.uniform(0.01, 0.2), pad)
        elif which == 1:
            obj = create_box(f"b{k}", pos, rng.uniform(0.02, 0.4, 3), pad)
        else:
            obj = create_cylinder(f"c{k}", pos, rng.uniform(0.02, 0.2), rng.uniform(0.05, 0.5), pad)
        got = {i for i, _ in model.env_collisions(q, [obj])}
        want = set()
        for i, (c, r) in enumerate(zip(centers, model.radii)):
            if checker.check_collision(create_sphere("a", c, r), obj).in_collision:
                want.add(i)
        assert got == want, obj.name
        hits += bool(want)
    assert 50 < hits < 950


def test_env_matches_collision_lib_with_margin():
    margin = 0.03
    cfg = synthetic([[0, 0, 0.1], [0.3, 0.1, 0.0], [0.0, 0.2, 0.2]], [0.04, 0.05, 0.03, 0.06], margin=margin)
    model = ArmCollisionModel.from_config(cfg)
    checker = CollisionChecker()
    checker.collision_margin = margin
    rng = np.random.default_rng(11)
    q = np.array([0.4, -0.3, 0.7])
    centers = model.sphere_centers(q)
    hits = 0
    for k in range(600):
        pos = rng.uniform(-0.5, 0.5, 3)
        if k % 2:
            obj = create_box(f"b{k}", pos, rng.uniform(0.02, 0.4, 3))
        else:
            obj = create_cylinder(f"c{k}", pos, rng.uniform(0.02, 0.2), rng.uniform(0.05, 0.5))
        got = {i for i, _ in model.env_collisions(q, [obj])}
        want = {
            i
            for i, (c, r) in enumerate(zip(centers, model.radii))
            if checker.check_collision(create_sphere("a", c, r), obj).in_collision
        }
        assert got == want, obj.name
        hits += bool(want)
    assert 30 < hits < 570


def test_relaxed_env_checked_without_margin():
    cfg = synthetic([[0, 0, 0.3]], [0.05, 0.05], margin=0.02)
    model = ArmCollisionModel.from_config(cfg)
    q = np.zeros(1)
    centers = model.sphere_centers(q)
    top = int(np.argmax(centers[:, 2]))
    box = create_box("b", centers[top] + [0.0, 0.0, model.radii[top] + 0.01 + 0.05], [0.1, 0.1, 0.1])
    assert model.env_collisions(q, [box], margin=0.0) == []
    hit = model.env_collisions(q, [box])
    assert hit and model.first_collision(q, [box]) is not None
    assert model.first_collision(q, [box], relaxed_env=frozenset(hit)) is None
    assert model.first_collision(q, [box], relaxed_env=frozenset({(len(model.spheres) - 1, "other")})) is not None


def test_env_random_spheres_one_by_one():
    cfg = synthetic([[0, 0, 0]], [0.05, 0.05])
    cfg.COLLISION_MARGIN = 0.0
    model = ArmCollisionModel.from_config(cfg)
    checker = CollisionChecker()
    checker.collision_margin = 0.0
    rng = np.random.default_rng(3)
    for k in range(1000):
        pos = rng.uniform(-0.5, 0.5, 3)
        r = rng.uniform(0.01, 0.1)
        model.radii = np.full(len(model.spheres), r)
        obj = [
            create_sphere("o", rng.uniform(-0.5, 0.5, 3), rng.uniform(0.01, 0.2)),
            create_box("o", rng.uniform(-0.5, 0.5, 3), rng.uniform(0.02, 0.4, 3)),
            create_cylinder("o", rng.uniform(-0.5, 0.5, 3), rng.uniform(0.02, 0.2), rng.uniform(0.05, 0.5)),
        ][k % 3]
        centers = np.tile(pos, (len(model.spheres), 1))
        got = bool(model._env_hits(centers, obj)[0])
        assert got == checker.check_collision(create_sphere("a", pos, r), obj).in_collision


@pytest.mark.parametrize("path", PATHS, ids=IDS)
def test_named_poses_free(path):
    cfg = config_of(path)
    model = ArmCollisionModel.from_config(cfg)
    for name, q in chain_poses(cfg).items():
        hit = model.first_collision(q, [])
        assert hit is None, f"{path.name} pose {name!r} collides: {hit}"


@pytest.mark.parametrize("path", PATHS, ids=IDS)
def test_random_poses_not_all_colliding(path):
    cfg = config_of(path)
    model = ArmCollisionModel.from_config(cfg)
    qs = random_poses(model, cfg, 200, 11)
    free = sum(model.first_collision(q, []) is None for q in qs) / len(qs)
    # every chain draws its own random pose, so the free shares of the chains multiply: compare per chain
    per_chain = free ** (1.0 / len(getattr(cfg, "ARM_CHAINS", None) or [None]))
    assert per_chain > 0.2, f"{path.name}: {free:.2f} of random poses free, {per_chain:.2f} per chain"


@pytest.mark.parametrize("path", PATHS, ids=IDS)
def test_exempt_pairs_only_always_colliding(path):
    cfg = config_of(path)
    model = ArmCollisionModel.from_config(cfg)
    qs = random_poses(model, cfg, 50, 99)
    for a, b in model.exempt_pairs:
        assert a < b
        reach = model.radii[a] + model.radii[b] + model.margin
        for q in qs:
            c = model.sphere_centers(q)
            assert np.linalg.norm(c[a] - c[b]) < reach
        assert not any(tuple(p) == (a, b) for p in model.self_pairs.tolist())


def test_self_pairs_rules():
    cfg = synthetic([[0, 0, 0.3], [0, 0, 0.3], [0, 0, 0.3]], [0.05] * 4)
    model = ArmCollisionModel.from_config(cfg)
    for a, b in model.self_pairs:
        assert a < b
        sa, sb = model.spheres[a], model.spheres[b]
        assert sa.chain != sb.chain or abs(sa.segment - sb.segment) >= 2


def test_exempt_pair_for_overlapping_far_segments():
    # joints turn about z only, so the pose never changes the centers: pairs that overlap once overlap always
    cfg = synthetic([[0, 0, 0.25], [0, 0, 0.25], [0, 0, 0.25]], [0.2] * 4, margin=0.2)
    model = ArmCollisionModel.from_config(cfg)
    assert model.exempt_pairs
    centers = model.sphere_centers(np.zeros(3))
    for a, b in model.exempt_pairs:
        assert np.linalg.norm(centers[a] - centers[b]) < model.radii[a] + model.radii[b] + model.margin
    listed = {tuple(p) for p in model.self_pairs.tolist()}
    assert not (listed & model.exempt_pairs)
    # pairs two segments apart that do not overlap stay checked
    assert listed


def test_dual_home_free():
    cfg = config_of(DUAL_DESCRIPTION)
    model = ArmCollisionModel.from_config(cfg)
    q = np.concatenate([np.asarray(cfg.HOME_CONFIG_PER_CHAIN[c], dtype=float) for c in cfg.ARM_CHAINS])
    assert model.self_collisions(q) == []


def folded_arm():
    """The reference arm in a pose whose only collisions are between its own links (link2 folded onto the base)."""
    model = ArmCollisionModel.from_config(config_of(REF_ARM_DESCRIPTION))
    rng = np.random.default_rng(5)
    for q in rng.uniform(model._lower, model._upper, size=(4000, model.num_joints)):
        pairs = model.self_collisions(q)
        labels = {model.spheres[i].label for p in pairs for i in p}
        if len(pairs) >= 2 and "link2" in labels:
            return model, q, pairs
    raise AssertionError("no folded pose found")


def test_folded_arm_self_collision():
    model, q, pairs = folded_arm()
    hit = model.first_collision(q, [])
    # the first overlapping pair of the arm's own spheres, no scene object involved
    assert hit == (model.spheres[pairs[0][0]].label, model.spheres[pairs[0][1]].label)


def test_ignore_skips_pairs():
    model, q, pairs = folded_arm()
    assert model.first_collision(q, [], ignore=frozenset(pairs)) is None
    rest = model.first_collision(q, [], ignore=frozenset(pairs[:1]))
    if len(pairs) == 1:
        assert rest is None
    else:
        assert rest == (model.spheres[pairs[1][0]].label, model.spheres[pairs[1][1]].label)


def test_margin_from_description():
    cfg = synthetic([[0, 0, 0.3]], [0.05, 0.05], margin=0.02)
    model = ArmCollisionModel.from_config(cfg)
    q = np.zeros(1)
    centers = model.sphere_centers(q)
    radius = float(model.radii[0])
    for gap, expect in ((model.margin / 2, True), (2 * model.margin, False)):
        # a sphere object of radius 0.03 whose surface is `gap` from the nearest arm sphere surface
        pos = centers[0] + np.array([radius + 0.03 + gap, 0, 0])
        hit = model.first_collision(q, [create_sphere("ball", pos, 0.03)])
        assert (hit == ("base", "ball")) is expect
