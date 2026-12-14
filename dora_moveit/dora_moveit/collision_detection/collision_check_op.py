#!/usr/bin/env python3
"""Collision check operator: checks joint positions against the scene, the arm itself and a point cloud.

The arm is the collision model of the arm description (``ArmCollisionModel``, spheres along the links, every
chain of a multi-chain description; labels of a multi-chain description start with ``<chain>/``). The scene
starts empty.

Inputs:
    check_request (float32[], rad): joint positions, every chain's joints concatenated in chain order.
    scene_update (uint8[] JSON): a full scene broadcast ``{"world_objects": [...], "version": int}`` (replaces
        the scene; a version not newer than the last one applied is ignored) or a single command
        ``{"action": "add", "object": {...}}`` / ``{"action": "remove", "name": str}`` / ``{"action": "clear"}``.
        An object is ``{"name", "type": "sphere" | "box" | "cylinder", "position": [x, y, z], "dimensions"}``
        with dimensions ``[r]``, ``[x, y, z]`` or ``[r, h]`` (other types are read as a cylinder); positions are in
        the description's world frame (where the chains are mounted). An update that
        cannot be read leaves the scene unchanged.
    pointcloud (float32[], m): N x 3 points, row-major, in the description's world frame (where the
        chains are mounted); replaces the previous cloud. A
        frame whose length is not a multiple of 3 is dropped and the previous cloud is kept.

Outputs:
    collision_result (uint8[] JSON, metadata ``in_collision``), one per check_request:
        ``{"check_id": int, "in_collision": bool, "joint_positions": [...], "min_distance": float | null}``;
        ``min_distance`` is the smallest signed distance (m) from an arm sphere surface to a scene object surface,
        without the collision margin, null when the scene has no objects (the point cloud does not count). In
        collision it also carries ``"collision_info": {"object_a": str, "object_b": str, "type": "environment" |
        "self-collision" | "pointcloud"}``; checks run in that order (scene objects with the margin, the arm
        itself, the cloud) and the first hit is reported. A request with the wrong number of joints or a
        non-finite value gives ``{"check_id", "in_collision": true, "joint_positions", "error": str}``.
    scene_info (uint8[] JSON), after each scene_update applied: ``{"num_objects": int, "object_names": [...]}``.
"""

import json
import traceback
from typing import Optional

import numpy as np
import pyarrow as pa
from scipy.spatial import cKDTree

from dora_moveit.collision_detection.arm_model import ArmCollisionModel
from dora_moveit.collision_detection.collision_lib import (
    CollisionChecker,
    CollisionObject,
    create_box,
    create_cylinder,
    create_sphere,
    scene_object_type_error,
)
from dora_moveit.config import load_config

_DIMENSIONS = {"sphere": 1, "box": 3}


def parse_object(obj_data: dict) -> CollisionObject:
    """A scene object from its message form, read the same way as by the ``ompl`` planner."""
    name = obj_data["name"]
    kind = obj_data["type"]
    error = scene_object_type_error(kind)
    if error:
        raise ValueError(f"object {name!r}: {error}")
    position = np.asarray(obj_data["position"], dtype=float)
    dims = np.asarray(obj_data["dimensions"], dtype=float).reshape(-1)
    need = _DIMENSIONS.get(kind, 2)
    if position.shape != (3,) or dims.size < need:
        raise ValueError(f"object {name!r}: needs a position [x, y, z] and {need} dimension(s)")
    if not (np.all(np.isfinite(position)) and np.all(np.isfinite(dims[:need]))):
        raise ValueError(f"object {name!r}: position and dimensions must be finite")
    if kind == "sphere":
        return create_sphere(name, position, dims[0])
    if kind == "box":
        return create_box(name, position, dims[:3])
    if kind == "cylinder":
        return create_cylinder(name, position, dims[0], dims[1])
    raise AssertionError(f"no geometry for scene object type {kind!r}")  # SCENE_OBJECT_TYPES lists one more


class CollisionCheckOperator:
    """Scene, point cloud and arm collision model; answers collision checks for joint positions."""

    def __init__(self, config=None):
        self.config = load_config() if config is None else config
        self.model = ArmCollisionModel.from_config(self.config)
        self.checker = CollisionChecker()  # holds the scene objects
        self.check_count = 0
        self.last_scene_version = -1
        self._cloud: Optional[cKDTree] = None
        print(f"[collision] {len(self.model.spheres)} arm spheres, {self.model.num_joints} joints, "
              f"margin {self.model.margin} m")

    # --- scene -----------------------------------------------------------------------------------------------

    def process_scene_update(self, update: dict) -> None:
        """Apply a scene broadcast or a single add / remove / clear; raises without changing the scene."""
        if not isinstance(update, dict):
            raise TypeError("scene_update must be a JSON object")
        if "world_objects" in update:
            version = update.get("version", 0)
            if version <= self.last_scene_version:
                return
            objects = [parse_object(o) for o in update["world_objects"]]
            self.checker.clear_environment()
            for obj in objects:
                self.checker.add_environment_object(obj)
            self.last_scene_version = version
            return
        action = update.get("action", "add")
        if action == "add":
            if "object" in update:
                obj = parse_object(update["object"])
                self.checker.add_environment_object(obj)
                print(f"[collision] added object {obj.name}")
        elif action == "remove":
            name = update["name"]
            removed = self.checker.remove_environment_object(name)
            print(f"[collision] {'removed' if removed else 'no'} object {name}")
        elif action == "clear":
            self.checker.clear_environment()
            print("[collision] cleared the scene")
        else:
            print(f"[collision] unknown scene_update action {action!r}")

    def scene_info(self) -> dict:
        names = [obj.name for obj in self.checker.environment_objects]
        return {"num_objects": len(names), "object_names": names}

    # --- point cloud -----------------------------------------------------------------------------------------

    def update_pointcloud(self, points: np.ndarray) -> None:
        """Replace the point cloud with ``points`` (N x 3, metres); rows with a non-finite value are dropped."""
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"point cloud must be N x 3, got shape {points.shape}")
        points = points[np.all(np.isfinite(points), axis=1)]
        self._cloud = cKDTree(points) if len(points) else None

    def _cloud_distances(self, centers: np.ndarray) -> Optional[np.ndarray]:
        """Distance from each sphere center to its nearest cloud point, or None without a cloud."""
        if self._cloud is None:
            return None
        dist, _ = self._cloud.query(centers, k=1)
        return np.asarray(dist, dtype=float)

    # --- checks ----------------------------------------------------------------------------------------------

    def check(self, joint_positions) -> dict:
        self.check_count += 1
        try:
            q = np.asarray(joint_positions, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            return self._invalid([], "joint positions are not numbers")
        if q.shape[0] != self.model.num_joints:
            return self._invalid(q, f"expected {self.model.num_joints} joint positions, got {q.shape[0]}")
        if not np.all(np.isfinite(q)):
            return self._invalid(q, "joint positions must be finite")

        objects = list(self.checker.environment_objects)
        centers = self.model.sphere_centers(q)
        cloud = self._cloud_distances(centers)

        result = {
            "check_id": self.check_count,
            "in_collision": False,
            "joint_positions": q.tolist(),
            "min_distance": self.model.env_clearance(q, objects)[0] if objects else None,
        }

        info = None
        env = self.model.env_collisions(q, objects) if objects else []
        if env:
            sphere, name = env[0]
            info = (self.model.spheres[sphere].label, name, "environment")
        else:
            pairs = self.model.self_collisions(q)
            if pairs:
                a, b = pairs[0]
                info = (self.model.spheres[a].label, self.model.spheres[b].label, "self-collision")
            elif cloud is not None:
                hits = np.nonzero(cloud < self.model.radii + self.model.margin)[0]
                if hits.size:
                    info = (self.model.spheres[int(hits[0])].label, "pointcloud", "pointcloud")
        if info is not None:
            result["in_collision"] = True
            result["collision_info"] = {"object_a": info[0], "object_b": info[1], "type": info[2]}
        return result

    def _invalid(self, q, error: str) -> dict:
        positions = [float(v) if np.isfinite(v) else None for v in np.asarray(q, dtype=float).reshape(-1)]
        return {"check_id": self.check_count, "in_collision": True, "joint_positions": positions, "error": error}


def _bytes_of(value) -> bytes:
    return bytes(value.to_pylist()) if hasattr(value, "to_pylist") else bytes(value)


def _floats_of(value) -> np.ndarray:
    if hasattr(value, "to_numpy"):
        return np.asarray(value.to_numpy(zero_copy_only=False), dtype=float).reshape(-1)
    return np.frombuffer(bytes(value), dtype=np.float32).astype(float)


def _json_bytes(payload: dict) -> pa.Array:
    return pa.array(list(json.dumps(payload, allow_nan=False).encode("utf-8")), type=pa.uint8())


def _on_check_request(op: CollisionCheckOperator, node, value) -> None:
    result = op.check(_floats_of(value))
    node.send_output("collision_result", _json_bytes(result), metadata={"in_collision": result["in_collision"]})
    if "error" in result:
        print(f"[collision] check #{result['check_id']}: {result['error']}")


def _on_scene_update(op: CollisionCheckOperator, node, value) -> None:
    op.process_scene_update(json.loads(_bytes_of(value).decode("utf-8")))
    node.send_output("scene_info", _json_bytes(op.scene_info()))


def _on_pointcloud(op: CollisionCheckOperator, value) -> None:
    flat = _floats_of(value)
    if flat.size % 3:
        print(f"[collision] pointcloud of {flat.size} values is not N x 3; frame dropped, previous cloud kept")
        return
    op.update_pointcloud(flat.reshape(-1, 3))


def handle_event(op: CollisionCheckOperator, node, event) -> None:
    """Handle one INPUT event; an error is printed and the event dropped, the node keeps running."""
    input_id = event["id"]
    try:
        if input_id == "check_request":
            _on_check_request(op, node, event["value"])
        elif input_id == "scene_update":
            _on_scene_update(op, node, event["value"])
        elif input_id == "pointcloud":
            _on_pointcloud(op, event["value"])
    except Exception as exc:  # noqa: BLE001 - one bad message must not stop the node
        print(f"[collision] {input_id} dropped: {exc}")
        traceback.print_exc()


def main():
    from dora import Node

    node = Node()
    op = CollisionCheckOperator()
    print("[collision] ready")
    for event in node:
        if event["type"] == "INPUT":
            handle_event(op, node, event)
        elif event["type"] == "STOP":
            break


if __name__ == "__main__":
    main()
