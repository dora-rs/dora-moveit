"""Arm collision model built from the arm description: frames along the chain and sphere strings along links.

Forward kinematics follows the link transforms of the robot config (translation first, ``R = Rz(y) Ry(p) Rx(r)``,
then the joint rotation about its axis), the same math as the IK operator. Each collision entry becomes a string
of spheres along the link it belongs to, so a long link is covered by spheres no further apart than their radius.

Frame 0 is the chain base, frame i (i >= 1) is the frame of joint i after its rotation. Collision entry i (entry 0
is the base) belongs to frame i; its string runs from frame i to frame i + 1. The string of the last entry
continues from the last joint frame to the tool point when the config has an ``EE_OFFSET``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

_MERGE_EPS = 1e-9
_EXEMPT_SAMPLES = 200
_warned_shapes: set = set()


def _rot_xyz(rpy: Sequence[float]) -> np.ndarray:
    r, p, y = (float(v) for v in rpy)
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return rz @ ry @ rx


def _rot_axis(angle: float, axis: Sequence[float]) -> np.ndarray:
    ax = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(ax)
    if norm < 1e-10:
        return np.eye(3)
    ax = ax / norm
    k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def pose_from_xyz_rpy(xyz: Sequence[float], rpy: Sequence[float]) -> np.ndarray:
    """4x4 pose with translation ``xyz`` and rotation ``Rz(yaw) Ry(pitch) Rx(roll)``."""
    T = np.eye(4)
    T[:3, :3] = _rot_xyz(rpy)
    T[:3, 3] = np.asarray(xyz, dtype=float)
    return T


def frame_poses(link_transforms: List[dict], q: np.ndarray, base: Optional[np.ndarray] = None) -> np.ndarray:
    """Poses of the chain frames, shape (n + 1, 4, 4): the base, then each joint frame after its rotation."""
    n = len(link_transforms)
    q = np.asarray(q, dtype=float)
    T = np.eye(4) if base is None else np.array(base, dtype=float)
    out = np.empty((n + 1, 4, 4))
    out[0] = T
    for i, tf in enumerate(link_transforms):
        T = T @ pose_from_xyz_rpy(tf["xyz"], tf["rpy"])
        joint = np.eye(4)
        joint[:3, :3] = _rot_axis(q[i], tf.get("axis", [0, 0, 1]))
        T = T @ joint
        out[i + 1] = T
    return out


@dataclass(frozen=True)
class Sphere:
    """A sphere on a string: its center lies between frame ``frame``'s origin and the next end point at ``t``.

    The next end point is the origin of frame ``frame + 1``, or the tool point for the sphere of the tool string.
    """

    label: str
    segment: int
    chain: int
    frame: int
    t: float
    radius: float


def _bounding_radius(shape: str, size: Sequence[float]) -> float:
    size = [float(v) for v in size]
    if shape == "sphere":
        return size[0]
    if shape not in _warned_shapes:
        _warned_shapes.add(shape)
        print(f"[collision] {shape} collision shape replaced by its bounding sphere")
    if shape == "cylinder":
        return math.sqrt(size[0] ** 2 + (size[1] / 2) ** 2)
    if shape == "box":
        return 0.5 * math.sqrt(sum(v * v for v in size))
    if shape == "capsule":
        return size[0] + size[1] / 2
    raise ValueError(f"unsupported collision shape {shape!r}")


class _Chain:
    """One chain: frame layout, sphere strings, and the index arrays that turn frame origins into centers."""

    def __init__(self, index: int, prefix: str, transforms: List[dict], geometry, tool, mount: Optional[np.ndarray]):
        self.index = index
        self.transforms = transforms
        self.mount = mount
        self.num_joints = len(transforms)
        self.tool = None if tool is None else np.asarray(tool, dtype=float)
        n = self.num_joints
        radii = [_bounding_radius(shape, size) for shape, size in geometry][: n + 1]
        m = len(radii)

        dist = [float(np.linalg.norm(np.asarray(tf["xyz"], dtype=float))) for tf in transforms]
        merged = []
        for i in range(n):
            ends = [radii[j] for j in (i, i + 1) if j < m]
            limit = min(ends) if ends else 0.0
            merged.append(dist[i] <= max(limit, _MERGE_EPS))
        node = [0]
        for i in range(n):
            node.append(node[-1] + (0 if merged[i] else 1))

        def label(i: int) -> str:
            return prefix + ("base" if i == 0 else f"link{i}")

        spheres: List[Sphere] = []
        self.tool_flags: List[bool] = []

        def string(lab, seg, frame, r, length, is_tool):
            k = max(1, math.ceil(length / r - 1e-12)) if r > 0 and length > _MERGE_EPS else 1
            for j in range(k + 1):
                spheres.append(Sphere(lab, seg, index, frame, j / k, r))
                self.tool_flags.append(is_tool)

        for i in range(m):
            if i < n and not merged[i]:
                string(label(i), node[i], i, radii[i], dist[i], False)
            else:
                spheres.append(Sphere(label(i), node[i], index, i, 0.0, radii[i]))
                self.tool_flags.append(False)

        if self.tool is not None and m > 0:
            start = min(m, n)
            length = float(np.linalg.norm(self.tool))
            if length > _MERGE_EPS:
                string(prefix + "tool", node[start], start, radii[m - 1], length, True)
        self.spheres = spheres
        self.frame_idx = np.array([s.frame for s in spheres], dtype=int)
        self.t = np.array([s.t for s in spheres], dtype=float)
        # Index of the end point in the origin table: frames 0..n, then the tool point at n + 1.
        self.end_idx = np.array(
            [n + 1 if tool_flag else min(s.frame + 1, n) for s, tool_flag in zip(spheres, self.tool_flags)], dtype=int
        )

    def origins(self, q: np.ndarray) -> np.ndarray:
        frames = frame_poses(self.transforms, q, self.mount)
        tool_point = frames[-1][:3, 3] if self.tool is None else frames[-1][:3, :3] @ self.tool + frames[-1][:3, 3]
        return np.vstack([frames[:, :3, 3], tool_point])

    def centers(self, q: np.ndarray) -> np.ndarray:
        o = self.origins(q)
        t = self.t[:, None]
        return o[self.frame_idx] * (1 - t) + o[self.end_idx] * t


def _limits(config, n: int, lower=None, upper=None) -> Tuple[np.ndarray, np.ndarray]:
    """Joint limits of a chain with ``n`` joints; the config-wide limits apply when their size fits, else +-pi."""
    lower = getattr(config, "JOINT_LOWER_LIMITS", None) if lower is None else lower
    upper = getattr(config, "JOINT_UPPER_LIMITS", None) if upper is None else upper
    if lower is None or upper is None or np.size(lower) != n or np.size(upper) != n:
        return np.full(n, -math.pi), np.full(n, math.pi)
    return np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)


class ArmCollisionModel:
    """Spheres along the arm's links, positioned from joint angles.

    ``spheres`` and ``radii`` are in the order of the rows of ``sphere_centers(q)``.
    """

    def __init__(self, chains: List[_Chain], margin: float, limits: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None):
        self._chains = chains
        self.spheres: Tuple[Sphere, ...] = tuple(s for c in chains for s in c.spheres)
        self.radii = np.array([s.radius for s in self.spheres], dtype=float)
        self.num_joints = sum(c.num_joints for c in chains)
        self.margin = float(margin)
        if limits is None:
            limits = [(np.full(c.num_joints, -math.pi), np.full(c.num_joints, math.pi)) for c in chains]
        self._lower = np.concatenate([np.asarray(lo, dtype=float) for lo, _ in limits]) if limits else np.zeros(0)
        self._upper = np.concatenate([np.asarray(hi, dtype=float) for _, hi in limits]) if limits else np.zeros(0)
        self._build_pairs()

    def _build_pairs(self) -> None:
        count = len(self.spheres)
        chain = np.array([s.chain for s in self.spheres], dtype=int)
        segment = np.array([s.segment for s in self.spheres], dtype=int)
        ia, ib = np.triu_indices(count, k=1)
        keep = (chain[ia] != chain[ib]) | (np.abs(segment[ia] - segment[ib]) >= 2)
        ia, ib = ia[keep], ib[keep]
        same = chain[ia] == chain[ib]
        exempt = set()
        if same.any() and self.num_joints > 0:
            rng = np.random.default_rng(0)
            cand_a, cand_b = ia[same], ib[same]
            always = np.ones(cand_a.shape[0], dtype=bool)
            reach = self.radii[cand_a] + self.radii[cand_b] + self.margin
            for _ in range(_EXEMPT_SAMPLES):
                centers = self.sphere_centers(rng.uniform(self._lower, self._upper))
                always &= np.linalg.norm(centers[cand_a] - centers[cand_b], axis=1) < reach
                if not always.any():
                    break
            exempt = {(int(a), int(b)) for a, b in zip(cand_a[always], cand_b[always])}
        self.exempt_pairs: FrozenSet[Tuple[int, int]] = frozenset(exempt)
        print(f"[arm_model] {len(exempt)} sphere pair(s) always overlap and are not checked")
        if exempt:
            drop = np.fromiter(((int(a), int(b)) in exempt for a, b in zip(ia, ib)), dtype=bool, count=ia.shape[0])
            ia, ib = ia[~drop], ib[~drop]
        self.self_pairs = np.stack([ia, ib], axis=1).astype(int) if ia.size else np.zeros((0, 2), dtype=int)
        self._pair_reach = self.radii[self.self_pairs[:, 0]] + self.radii[self.self_pairs[:, 1]] + self.margin

    @classmethod
    def from_config(cls, config, chains: Optional[List[str]] = None) -> "ArmCollisionModel":
        margin = float(getattr(config, "COLLISION_MARGIN", 0.0))
        tool = getattr(config, "EE_OFFSET", None)
        names = list(getattr(config, "ARM_CHAINS", None) or [])
        built: List[_Chain] = []
        if not names:
            if chains is not None and len(chains) > 0:
                raise ValueError(f"config has a single chain, got chains={chains!r}")
            built.append(_Chain(0, "", config.LINK_TRANSFORMS, config.COLLISION_GEOMETRY, tool, None))
            return cls(built, margin, [_limits(config, len(config.LINK_TRANSFORMS))])
        selected = names if chains is None else list(chains)
        for name in selected:
            if name not in names:
                raise ValueError(f"unknown chain {name!r}, config has {names}")
        per_tf: Dict = getattr(config, "LINK_TRANSFORMS_PER_CHAIN", {})
        per_lo: Dict = getattr(config, "JOINT_LOWER_LIMITS_PER_CHAIN", {})
        per_hi: Dict = getattr(config, "JOINT_UPPER_LIMITS_PER_CHAIN", {})
        limits = []
        per_geo: Dict = getattr(config, "COLLISION_GEOMETRY_PER_CHAIN", {})
        mounts: Dict = getattr(config, "ARM_BASE_TRANSFORMS", {})
        # Without per-chain limits, every chain takes the config-wide limits when their size fits its joint count.
        for i, name in enumerate(selected):
            mount = mounts.get(name)
            n_joints = len(per_tf.get(name, config.LINK_TRANSFORMS))
            limits.append(_limits(config, n_joints, per_lo.get(name), per_hi.get(name)))
            built.append(
                _Chain(
                    i,
                    f"{name}/",
                    per_tf.get(name, config.LINK_TRANSFORMS),
                    per_geo.get(name, config.COLLISION_GEOMETRY),
                    tool,
                    None if mount is None else pose_from_xyz_rpy(mount["xyz"], mount["rpy"]),
                )
            )
        return cls(built, margin, limits)

    def sphere_centers(self, q: np.ndarray) -> np.ndarray:
        """Sphere centers, shape (m, 3); ``q`` is the selected chains' joint angles, concatenated in chain order."""
        q = np.asarray(q, dtype=float).reshape(-1)
        if q.shape[0] != self.num_joints:
            raise ValueError(f"expected {self.num_joints} joint angles, got {q.shape[0]}")
        parts = []
        offset = 0
        for chain in self._chains:
            parts.append(chain.centers(q[offset : offset + chain.num_joints]))
            offset += chain.num_joints
        return np.vstack(parts) if parts else np.zeros((0, 3))

    def self_collisions(self, q: np.ndarray) -> List[Tuple[int, int]]:
        """Pairs of ``self_pairs`` that overlap at ``q``."""
        if self.self_pairs.shape[0] == 0:
            return []
        centers = self.sphere_centers(q)
        d = np.linalg.norm(centers[self.self_pairs[:, 0]] - centers[self.self_pairs[:, 1]], axis=1)
        return [(int(a), int(b)) for a, b in self.self_pairs[d < self._pair_reach]]

    def _env_hits(self, centers: np.ndarray, obj, margin: Optional[float] = None) -> np.ndarray:
        """Boolean per sphere: overlap with one scene object, following the primitive checks of the collision lib.

        ``margin`` replaces the model margin when given.
        """
        margin = self.margin if margin is None else float(margin)
        kind = getattr(obj.obj_type, "value", obj.obj_type)
        pos = np.asarray(obj.get_position(), dtype=float)
        dims = np.asarray(obj.get_padded_dimensions(), dtype=float)
        if kind == "box":
            closest = np.clip(centers, pos - dims / 2, pos + dims / 2)
        elif kind == "cylinder":
            z = np.clip(centers[:, 2], pos[2], pos[2] + dims[1])
            diff = centers[:, :2] - pos[:2]
            d = np.linalg.norm(diff, axis=1)
            scale = np.where(d > 1e-6, np.minimum(d, dims[0]) / np.where(d > 1e-6, d, 1.0), 0.0)
            closest = np.column_stack([pos[0] + diff[:, 0] * scale, pos[1] + diff[:, 1] * scale, z])
        else:
            closest = np.broadcast_to(pos, centers.shape)
            # a sphere object (and any other type, which is treated as one) reaches by its first dimension
            return np.linalg.norm(centers - closest, axis=1) < self.radii + dims[0] + margin
        return np.linalg.norm(centers - closest, axis=1) < self.radii + margin

    def env_collisions(
        self, q: np.ndarray, obstacles: Sequence, margin: Optional[float] = None
    ) -> List[Tuple[int, str]]:
        """``(sphere index, object name)`` for every arm sphere overlapping a scene object.

        ``margin`` replaces the model margin when given (0 for the touching test without safety margin).
        """
        if not len(obstacles):
            return []
        centers = self.sphere_centers(q)
        out = []
        for obj in obstacles:
            out.extend((int(i), obj.name) for i in np.nonzero(self._env_hits(centers, obj, margin))[0])
        return out

    def _signed_distances(self, centers: np.ndarray, obj) -> np.ndarray:
        """Signed distance per sphere from its surface to one scene object (negative when overlapping).

        Uses the same primitive conventions as ``_env_hits``; the model margin is not included.
        """
        kind = getattr(obj.obj_type, "value", obj.obj_type)
        pos = np.asarray(obj.get_position(), dtype=float)
        dims = np.asarray(obj.get_padded_dimensions(), dtype=float)
        if kind == "box":
            half = dims / 2
            q = np.abs(centers - pos) - half
            outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
            inside = np.minimum(np.max(q, axis=1), 0.0)
            return outside + inside - self.radii
        if kind == "cylinder":
            d_r = np.linalg.norm(centers[:, :2] - pos[:2], axis=1) - dims[0]
            d_z = np.maximum(pos[2] - centers[:, 2], centers[:, 2] - (pos[2] + dims[1]))
            outside = np.hypot(np.maximum(d_r, 0.0), np.maximum(d_z, 0.0))
            inside = np.minimum(np.maximum(d_r, d_z), 0.0)
            return outside + inside - self.radii
        # a sphere object (and any other type, which is treated as one) reaches by its first dimension
        return np.linalg.norm(centers - pos, axis=1) - dims[0] - self.radii

    def env_clearance(
        self, q: np.ndarray, obstacles: Sequence
    ) -> Tuple[Optional[float], Optional[str], Optional[str]]:
        """Smallest signed distance between any arm sphere surface and any scene object, in metres.

        Negative when they overlap; the model margin is not included. Returns ``(distance, sphere label,
        object name)``, or ``(None, None, None)`` when the scene is empty.
        """
        if not len(obstacles):
            return None, None, None
        centers = self.sphere_centers(q)
        best = None
        for obj in obstacles:
            dist = self._signed_distances(centers, obj)
            i = int(np.argmin(dist))
            if best is None or dist[i] < best[0]:
                best = (float(dist[i]), self.spheres[i].label, obj.name)
        return best

    def first_collision(
        self,
        q: np.ndarray,
        obstacles: Sequence,
        ignore: FrozenSet[Tuple[int, int]] = frozenset(),
        relaxed_env: FrozenSet[Tuple[int, str]] = frozenset(),
    ) -> Optional[Tuple[str, str]]:
        """Labels of the first colliding pair, scene objects before the arm itself; ``None`` when free.

        ``ignore`` holds sphere index pairs of the arm that are not checked against each other. ``relaxed_env``
        holds ``(sphere index, object name)`` pairs that are checked without the margin.
        """
        centers = self.sphere_centers(q)
        for obj in obstacles:
            hits = np.nonzero(self._env_hits(centers, obj))[0]
            if hits.size and relaxed_env:
                bare = self._env_hits(centers, obj, 0.0)
                hits = np.array([i for i in hits if (int(i), obj.name) not in relaxed_env or bare[i]], dtype=int)
            if hits.size:
                return self.spheres[int(hits[0])].label, obj.name
        if self.self_pairs.shape[0]:
            d = np.linalg.norm(centers[self.self_pairs[:, 0]] - centers[self.self_pairs[:, 1]], axis=1)
            for a, b in self.self_pairs[d < self._pair_reach]:
                if (int(a), int(b)) not in ignore:
                    return self.spheres[int(a)].label, self.spheres[int(b)].label
        return None
