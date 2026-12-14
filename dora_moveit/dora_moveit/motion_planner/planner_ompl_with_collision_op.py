#!/usr/bin/env python3
"""
OMPL Motion Planner Operator for Dora-MoveIt
============================================

Motion planning operator using OMPL-like algorithms with integrated
collision checking. Supports multiple planning algorithms:

- RRT (Rapidly-exploring Random Trees)
- RRT-Connect
- PRM (Probabilistic Roadmap)
- RRT* (Optimal RRT)

The planner checks the arm against the planning scene objects and against itself with the
collision spheres built from the arm description (arm_model.py). PLANNER_COLLISION=off
disables the checks.

Inputs:
    - plan_request: Planning request with start/goal configurations, optionally ``request_id`` (int) and
      ``execute`` (bool); both are copied onto plan_status and the trajectory metadata
    - scene_update: Updates to planning scene
    
Outputs:
    - trajectory: Planned trajectory (list of joint configurations)
    - plan_status: Planning result status

Key Feature: is_state_valid() callback embeds collision checking
"""

import json
import os
import time
import numpy as np
import pyarrow as pa
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass, field
from enum import Enum
from dora import Node
from dora_moveit.motion_planner.plan_ids import error_status, plan_ids, trajectory_metadata, with_ids

# Import collision library
from dora_moveit.collision_detection.collision_lib import (
    CollisionChecker,
    CollisionObject,
    create_sphere,
    create_box,
    create_cylinder,
    scene_object_type_error,
)
from dora_moveit.collision_detection.arm_model import ArmCollisionModel
from dora_moveit.config import load_config
from dora_moveit.config import is_dual_arm


class PlannerType(Enum):
    """Available planning algorithms"""
    RRT = "rrt"
    RRT_CONNECT = "rrt_connect"
    RRT_STAR = "rrt_star"
    PRM = "prm"


@dataclass
class PlanRequest:
    """Motion planning request"""
    start_config: np.ndarray
    goal_config: np.ndarray
    planner_type: PlannerType = PlannerType.RRT_CONNECT
    max_planning_time: float = 5.0
    goal_tolerance: float = 0.05
    check_start_goal: bool = True


@dataclass
class PlanResult:
    """Motion planning result"""
    success: bool
    trajectory: List[np.ndarray] = field(default_factory=list)
    planning_time: float = 0.0
    path_length: float = 0.0
    num_nodes: int = 0
    message: str = ""


@dataclass
class TreeNode:
    """Node in the RRT tree"""
    config: np.ndarray
    parent_idx: int = -1
    cost: float = 0.0


class OMPLPlanner:
    """
    OMPL-like motion planner with embedded collision checking.
    
    Implements RRT, RRT-Connect, and RRT* algorithms.
    """
    
    def __init__(self, num_joints: int = 7):
        self.num_joints = num_joints
        self.config = load_config()

        # Joint limits from robot config
        self.joint_limits_lower = self.config.JOINT_LOWER_LIMITS
        self.joint_limits_upper = self.config.JOINT_UPPER_LIMITS
        
        # Planning parameters
        self.step_size = 0.2  # Maximum step in joint space
        self.goal_bias = 0.1  # Probability of sampling goal
        self.max_iterations = 5000
        
        # Collision checker (the scene objects live in collision_checker.environment_objects)
        self.collision_checker = CollisionChecker()
        self._collision_on = self._read_collision_switch()

        # Arm collision model from the description; on a multi-chain description single-arm planning
        # uses the first chain, dual-arm planning all chains
        self._is_dual = is_dual_arm(self.config)
        chains = [list(self.config.ARM_CHAINS)[0]] if self._is_dual else None
        self.model = ArmCollisionModel.from_config(self.config, chains=chains)
        self.dual_model = ArmCollisionModel.from_config(self.config) if self._is_dual else None
        self._ignore_pairs = frozenset()
        self._relaxed_env = frozenset()

        # Dual-arm support
        if self._is_dual:
            self._dual_num_joints = self.num_joints * len(self.config.ARM_CHAINS)
            self._dual_lower = np.tile(self.joint_limits_lower, len(self.config.ARM_CHAINS))
            self._dual_upper = np.tile(self.joint_limits_upper, len(self.config.ARM_CHAINS))

        # Statistics
        self.collision_checks = 0

    @staticmethod
    def _read_collision_switch() -> bool:
        value = os.environ.get("PLANNER_COLLISION", "on")
        if value.lower() not in ("on", "off"):
            raise ValueError(f"PLANNER_COLLISION={value} is not valid; use on or off")
        if value.lower() == "off":
            print("[Planner] WARNING: PLANNER_COLLISION=off: collision checking is disabled")
            return False
        return True

    def _model_for(self, config: np.ndarray) -> ArmCollisionModel:
        if len(config) == self.model.num_joints:
            return self.model
        if self.dual_model is not None and len(config) == self.dual_model.num_joints:
            return self.dual_model
        raise ValueError(f"configuration has {len(config)} joints; expected {self.model.num_joints}"
                         + (f" or {self.dual_model.num_joints}" if self.dual_model is not None else ""))

    def add_obstacle(self, obj: CollisionObject):
        """Add obstacle to planning scene"""
        self.collision_checker.add_environment_object(obj)
        
    def clear_obstacles(self):
        """Clear all obstacles"""
        self.collision_checker.clear_environment()
        
    def is_state_valid(self, config: np.ndarray) -> bool:
        """
        Check if a configuration is collision-free: no arm sphere touches a scene object or another
        arm sphere (pairs in the current ignore set aside).

        This is the key callback used by OMPL planners.

        Args:
            config: Joint configuration

        Returns:
            True if valid (collision-free), False otherwise
        """
        if not self._collision_on:
            return True
        self.collision_checks += 1
        model = self._model_for(config)
        return model.first_collision(
            config, self.collision_checker.environment_objects, self._ignore_pairs, self._relaxed_env) is None
    
    def is_motion_valid(self, config1: np.ndarray, config2: np.ndarray, resolution: float = 0.05) -> bool:
        """
        Check if motion between two configs is valid.
        
        Args:
            config1: Start configuration
            config2: End configuration
            resolution: Interpolation resolution
            
        Returns:
            True if entire motion is collision-free
        """
        dist = np.linalg.norm(config2 - config1)
        num_steps = max(2, int(dist / resolution))
        
        for i in range(num_steps + 1):
            t = i / num_steps
            config = config1 + t * (config2 - config1)
            if not self.is_state_valid(config):
                return False
        
        return True
    
    def sample_random_config(self, dual_mode: bool = False) -> np.ndarray:
        """Sample a random configuration within joint limits"""
        if dual_mode and self._is_dual:
            return np.random.uniform(self._dual_lower, self._dual_upper)
        return np.random.uniform(self.joint_limits_lower, self.joint_limits_upper)
    
    def nearest_neighbor(self, nodes: List[TreeNode], config: np.ndarray) -> int:
        """Find nearest node in tree to given configuration"""
        min_dist = float('inf')
        nearest_idx = 0
        
        for i, node in enumerate(nodes):
            dist = np.linalg.norm(node.config - config)
            if dist < min_dist:
                min_dist = dist
                nearest_idx = i
        
        return nearest_idx
    
    def steer(self, from_config: np.ndarray, to_config: np.ndarray) -> np.ndarray:
        """Steer from one config towards another, limited by step size"""
        direction = to_config - from_config
        dist = np.linalg.norm(direction)
        
        if dist <= self.step_size:
            return to_config
        else:
            return from_config + (direction / dist) * self.step_size
    
    def extract_path(self, nodes: List[TreeNode], goal_idx: int) -> List[np.ndarray]:
        """Extract path from tree by backtracking from goal"""
        path = []
        idx = goal_idx
        
        while idx != -1:
            path.append(nodes[idx].config)
            idx = nodes[idx].parent_idx
        
        return list(reversed(path))
    
    def smooth_path(self, path: List[np.ndarray], iterations: int = 50) -> List[np.ndarray]:
        """Shortcut-based path smoothing"""
        if len(path) <= 2:
            return path
        
        smoothed = list(path)
        
        for _ in range(iterations):
            if len(smoothed) <= 2:
                break
            
            # Pick two random waypoints
            i = np.random.randint(0, len(smoothed) - 1)
            j = np.random.randint(i + 1, len(smoothed))
            
            if j - i <= 1:
                continue
            
            # Try to connect directly
            if self.is_motion_valid(smoothed[i], smoothed[j]):
                # Remove intermediate waypoints
                smoothed = smoothed[:i+1] + smoothed[j:]
        
        return smoothed
    
    # ==================== RRT Algorithm ====================
    
    def plan_rrt(self, request: PlanRequest) -> PlanResult:
        """
        RRT (Rapidly-exploring Random Trees) planner.
        
        Args:
            request: Planning request
            
        Returns:
            PlanResult with trajectory or failure info
        """
        start_time = time.time()
        self.collision_checks = 0
        
        # Initialize tree with start configuration
        nodes = [TreeNode(config=request.start_config, parent_idx=-1)]
        
        for iteration in range(self.max_iterations):
            # Check timeout
            if time.time() - start_time > request.max_planning_time:
                break
            
            # Sample random configuration (with goal bias)
            if np.random.random() < self.goal_bias:
                q_rand = request.goal_config
            else:
                q_rand = self.sample_random_config()
            
            # Find nearest node
            nearest_idx = self.nearest_neighbor(nodes, q_rand)
            q_near = nodes[nearest_idx].config
            
            # Steer towards random config
            q_new = self.steer(q_near, q_rand)
            
            # Check if motion is valid
            if self.is_motion_valid(q_near, q_new):
                # Add new node
                new_node = TreeNode(config=q_new, parent_idx=nearest_idx)
                nodes.append(new_node)
                
                # Check if goal reached
                if np.linalg.norm(q_new - request.goal_config) < request.goal_tolerance:
                    # Connect to goal
                    if self.is_motion_valid(q_new, request.goal_config):
                        goal_node = TreeNode(config=request.goal_config, parent_idx=len(nodes)-1)
                        nodes.append(goal_node)
                        
                        # Extract and smooth path
                        path = self.extract_path(nodes, len(nodes)-1)
                        path = self.smooth_path(path)
                        
                        # Compute path length
                        path_length = sum(np.linalg.norm(path[i+1] - path[i]) for i in range(len(path)-1))
                        
                        return PlanResult(
                            success=True,
                            trajectory=path,
                            planning_time=time.time() - start_time,
                            path_length=path_length,
                            num_nodes=len(nodes),
                            message=f"RRT found path with {len(path)} waypoints"
                        )
        
        return PlanResult(
            success=False,
            planning_time=time.time() - start_time,
            num_nodes=len(nodes),
            message=f"RRT failed after {self.max_iterations} iterations"
        )
    
    # ==================== RRT-Connect Algorithm ====================
    
    def plan_rrt_connect(self, request: PlanRequest) -> PlanResult:
        """
        RRT-Connect planner (bidirectional RRT).
        
        Args:
            request: Planning request
            
        Returns:
            PlanResult with trajectory or failure info
        """
        start_time = time.time()
        self.collision_checks = 0
        
        # Initialize two trees
        tree_a = [TreeNode(config=request.start_config, parent_idx=-1)]
        tree_b = [TreeNode(config=request.goal_config, parent_idx=-1)]
        a_is_start = True  # tree_a is rooted at the start; flipped on every swap
        
        for iteration in range(self.max_iterations):
            # Check timeout
            if time.time() - start_time > request.max_planning_time:
                break
            
            # Sample random configuration
            q_rand = self.sample_random_config()
            
            # Extend tree_a towards q_rand
            nearest_a = self.nearest_neighbor(tree_a, q_rand)
            q_new_a = self.steer(tree_a[nearest_a].config, q_rand)
            
            if self.is_motion_valid(tree_a[nearest_a].config, q_new_a):
                tree_a.append(TreeNode(config=q_new_a, parent_idx=nearest_a))
                
                # Try to connect tree_b to q_new_a
                nearest_b = self.nearest_neighbor(tree_b, q_new_a)
                q_connect = tree_b[nearest_b].config
                
                # Greedy extend towards q_new_a
                while True:
                    q_step = self.steer(q_connect, q_new_a)
                    
                    if not self.is_motion_valid(q_connect, q_step):
                        break
                    
                    tree_b.append(TreeNode(config=q_step, parent_idx=nearest_b))
                    nearest_b = len(tree_b) - 1
                    q_connect = q_step
                    
                    # Check if trees connected
                    if np.linalg.norm(q_step - q_new_a) < 0.01:
                        # Extract path from both trees
                        path_a = self.extract_path(tree_a, len(tree_a)-1)
                        path_b = self.extract_path(tree_b, len(tree_b)-1)
                        
                        # Combine paths
                        path = path_a + list(reversed(path_b))[1:]
                        if not a_is_start:
                            path.reverse()  # the combined path runs goal to start
                        path = self.smooth_path(path)

                        # Interpolate for smoother visualization
                        interpolated = []
                        for i in range(len(path) - 1):
                            interpolated.append(path[i])
                            for t in np.linspace(0.1, 0.9, 10):
                                interpolated.append(path[i] + t * (path[i+1] - path[i]))
                        interpolated.append(path[-1])
                        path = interpolated

                        # Compute path length
                        path_length = sum(np.linalg.norm(path[i+1] - path[i]) for i in range(len(path)-1))
                        
                        return PlanResult(
                            success=True,
                            trajectory=path,
                            planning_time=time.time() - start_time,
                            path_length=path_length,
                            num_nodes=len(tree_a) + len(tree_b),
                            message=f"RRT-Connect found path with {len(path)} waypoints"
                        )
            
            # Swap trees
            tree_a, tree_b = tree_b, tree_a
            a_is_start = not a_is_start
        
        return PlanResult(
            success=False,
            planning_time=time.time() - start_time,
            num_nodes=len(tree_a) + len(tree_b),
            message=f"RRT-Connect failed after {self.max_iterations} iterations"
        )
    
    def plan(self, request: PlanRequest) -> PlanResult:
        """
        Plan a path based on request parameters.
        
        Args:
            request: Planning request
            
        Returns:
            PlanResult with trajectory or failure info
        """
        self._ignore_pairs = frozenset()
        self._relaxed_env = frozenset()
        if self._collision_on and request.check_start_goal:
            model = self._model_for(request.goal_config)
            objects = self.collision_checker.environment_objects
            hit = model.first_collision(request.goal_config, objects)
            if hit is not None:
                return PlanResult(success=False, message=f"goal in collision: {hit[0]} vs {hit[1]}")
            touching = model.env_collisions(request.start_config, objects, margin=0.0)
            if touching:
                sphere, name = touching[0]
                return PlanResult(success=False,
                                  message=f"start in collision: {model.spheres[sphere].label} vs {name}")
            band = model.env_collisions(request.start_config, objects)
            if band:
                self._relaxed_env = frozenset(band)
                for name in dict.fromkeys(n for _, n in band):
                    label = next(model.spheres[i].label for i, n in band if n == name)
                    print(f"[Planner] WARNING: start within the collision margin of {name} ({label}): "
                          "checked without margin for this plan")
            pairs = model.self_collisions(request.start_config)
            if pairs:
                names = ", ".join(f"{model.spheres[i].label} vs {model.spheres[j].label}" for i, j in pairs)
                print(f"[Planner] WARNING: start in self-collision ({names}): "
                      "these pairs are ignored for this plan")
                self._ignore_pairs = frozenset((int(i), int(j)) for i, j in pairs)

        # Select planner
        try:
            if request.planner_type == PlannerType.RRT:
                result = self.plan_rrt(request)
            else:
                result = self.plan_rrt_connect(request)  # RRT-Connect is the default
        finally:
            self._ignore_pairs = frozenset()
            self._relaxed_env = frozenset()
        
        print(f"  Collision checks: {self.collision_checks}")
        return result


class PlannerOperator:
    """
    Dora operator for OMPL motion planning.
    """

    def __init__(self):
        config = load_config()
        self.planner = OMPLPlanner(num_joints=config.NUM_JOINTS)
        self.plan_count = 0
        self.last_scene_version = -1  # Track scene version to avoid redundant updates

        print("OMPL Planner operator initialized")
        print(f"  Collision margin: {self.planner.model.margin * 1000:.1f}mm")
        print(f"  Obstacles: {len(self.planner.collision_checker.environment_objects)}")
        
    def process_plan_request(self, request_data: dict) -> Tuple[List[np.ndarray], dict]:
        """
        Process a planning request.
        
        Args:
            request_data: Dictionary with planning request
            
        Returns:
            Tuple of (trajectory, status_dict)
        """
        self.plan_count += 1
        
        start_config = np.array(request_data["start"])
        goal_config = np.array(request_data["goal"])
        planner_type = PlannerType(request_data.get("planner", "rrt_connect"))
        max_time = request_data.get("max_time", 5.0)
        dual_mode = request_data.get("mode") == "dual_arm"

        # In dual-arm mode, temporarily adjust planner dimensions
        if dual_mode and self.planner._is_dual:
            orig_num_joints = self.planner.num_joints
            orig_lower = self.planner.joint_limits_lower
            orig_upper = self.planner.joint_limits_upper
            self.planner.num_joints = self.planner._dual_num_joints
            self.planner.joint_limits_lower = self.planner._dual_lower
            self.planner.joint_limits_upper = self.planner._dual_upper

        request = PlanRequest(
            start_config=start_config,
            goal_config=goal_config,
            planner_type=planner_type,
            max_planning_time=max_time
        )
        
        print(f"\n[Plan #{self.plan_count}] {planner_type.value}")
        print(f"  Start: {start_config[:3]}...")
        print(f"  Goal:  {goal_config[:3]}...")
        
        try:
            result = self.planner.plan(request)
        finally:
            # Restore single-arm dimensions
            if dual_mode and self.planner._is_dual:
                self.planner.num_joints = orig_num_joints
                self.planner.joint_limits_lower = orig_lower
                self.planner.joint_limits_upper = orig_upper


        status = {
            "plan_id": self.plan_count,
            "success": result.success,
            "planning_time": result.planning_time,
            "path_length": result.path_length,
            "num_waypoints": len(result.trajectory),
            "num_nodes": result.num_nodes,
            "message": result.message
        }
        
        if result.success:
            print(f"  SUCCESS: {len(result.trajectory)} waypoints, {result.planning_time:.3f}s")
        else:
            print(f"  FAILED: {result.message}")
        
        return result.trajectory, status
    
    def process_scene_update(self, update_data: dict):
        """
        Process scene update.

        Args:
            update_data: Dictionary with scene update. Can be:
                - Single object update: {"action": "add/remove/clear", "object": {...}}
                - Full scene broadcast: {"world_objects": [...], "attached_objects": [...]}
        """
        # Check if this is a full scene broadcast from planning_scene_op
        if "world_objects" in update_data:
            # Check scene version to avoid redundant updates
            scene_version = update_data.get("version", 0)
            if scene_version <= self.last_scene_version:
                return  # Already processed this version

            # Full scene sync: every object is read before the scene changes, so a broadcast with an object
            # that cannot be read is refused whole and the previous obstacles and version stay
            objects = [self._parse_obstacle(obj_data) for obj_data in update_data.get("world_objects", [])]
            self.planner.clear_obstacles()
            for obj in objects:
                self.planner.add_obstacle(obj)
                print(f"[Planner] Added obstacle: {obj.name}")
            self.last_scene_version = scene_version
            return

        # Otherwise handle as single object command
        action = update_data.get("action", "add")

        if action == "add":
            if "object" in update_data:
                obj = self._parse_obstacle(update_data["object"])
                self.planner.add_obstacle(obj)
                print(f"[Planner] Added obstacle: {obj.name}")
        elif action == "remove":
            self.planner.collision_checker.remove_environment_object(update_data["name"])
            print(f"[Planner] Removed obstacle: {update_data['name']}")
        elif action == "clear":
            self.planner.clear_obstacles()
            print("[Planner] Cleared all obstacles")

    def _parse_obstacle(self, obj_data: dict) -> CollisionObject:
        """An obstacle from its message form; raises ValueError for a type that is not a scene object type."""
        kind = obj_data["type"]
        error = scene_object_type_error(kind)
        if error:
            raise ValueError(f"object {obj_data['name']!r}: {error}")
        if kind == "sphere":
            return create_sphere(obj_data["name"], np.array(obj_data["position"]), obj_data["dimensions"][0])
        if kind == "box":
            return create_box(obj_data["name"], np.array(obj_data["position"]), np.array(obj_data["dimensions"]))
        if kind == "cylinder":
            return create_cylinder(obj_data["name"], np.array(obj_data["position"]),
                                   obj_data["dimensions"][0], obj_data["dimensions"][1])
        raise AssertionError(f"no geometry for scene object type {kind!r}")  # SCENE_OBJECT_TYPES lists one more


def main():
    """Main entry point for Dora OMPL planner operator"""
    print("=== Dora-MoveIt OMPL Planner Operator ===")
    
    node = Node()
    planner_op = PlannerOperator()
    
    print("Planner ready, waiting for requests...")
    
    for event in node:
        event_type = event["type"]
        
        if event_type == "INPUT":
            input_id = event["id"]
            
            if input_id == "plan_request":
                ids = None  # the request's ids, once read: a failure after that carries them
                try:
                    value = event["value"]
                    if hasattr(value, 'to_pylist'):
                        request_bytes = bytes(value.to_pylist())
                    else:
                        request_bytes = bytes(value)

                    request_data = json.loads(request_bytes.decode('utf-8'))

                    try:
                        ids = plan_ids(request_data)
                    except ValueError as exc:
                        planner_op.plan_count += 1
                        status = error_status(planner_op.plan_count, str(exc))
                        node.send_output(
                            "plan_status",
                            pa.array(list(json.dumps(status).encode('utf-8')), type=pa.uint8()),
                            metadata={"success": False}
                        )
                        continue

                    trajectory, status = planner_op.process_plan_request(request_data)

                    # Send status
                    status_bytes = json.dumps(with_ids(status, ids)).encode('utf-8')
                    node.send_output(
                        "plan_status",
                        pa.array(list(status_bytes), type=pa.uint8()),
                        metadata={"success": status["success"]}
                    )

                    # Send trajectory if successful
                    if trajectory:
                        # Flatten trajectory for transmission
                        traj_flat = np.array([q for q in trajectory]).flatten()
                        num_joints_out = len(trajectory[0]) if trajectory else planner_op.planner.num_joints
                        node.send_output(
                            "trajectory",
                            pa.array(traj_flat, type=pa.float32()),
                            metadata=trajectory_metadata(len(trajectory), num_joints_out, ids)
                        )

                except Exception as e:
                    print(f"[Planner] Error processing plan_request: {e}")
                    import traceback
                    traceback.print_exc()
                    # Send failure status
                    status = error_status(planner_op.plan_count, str(e), ids)
                    status_bytes = json.dumps(status).encode('utf-8')
                    node.send_output("plan_status", pa.array(list(status_bytes), type=pa.uint8()))
                    
            elif input_id == "scene_update":
                try:
                    value = event["value"]
                    if hasattr(value, 'to_pylist'):
                        update_bytes = bytes(value.to_pylist())
                    else:
                        update_bytes = bytes(value)
                    
                    update_data = json.loads(update_bytes.decode('utf-8'))
                    planner_op.process_scene_update(update_data)
                    
                except Exception as e:
                    print(f"[Planner] Scene update error: {e}")
                    
        elif event_type == "STOP":
            print("OMPL planner stopping...")
            break


if __name__ == "__main__":
    main()

