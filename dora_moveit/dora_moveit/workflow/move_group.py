#!/usr/bin/env python3
"""
MoveGroup: High-level motion planning API for dora-moveit
==========================================================
Provides a synchronous, blocking API similar to ROS MoveIt's
MoveGroupCommander, running on top of the dora dataflow.

All dora Node operations (next/send_output) happen on a single thread
to avoid "Already borrowed" errors from dora-rs.

The arm's state comes from the adapter's ``arm_joint_state`` (docs/ARM_CONTROLLER_CONTRACT.md), read by
joint name against the arm description: ROBOT_DESCRIPTION is required. ``stop()``, ``estop()`` and
``release()`` go through the safety gate (``stop_request``, ``estop_request``, ``release_request``; answers
on ``gate_status``).

Gripper (an adapter that declares one): ``set_gripper(position, effort=None)``, ``open_gripper()`` and
``close_gripper()`` go through the gate (``end_effector_request``) and wait for the adapter's end state
(``"reached"``, ``"blocked"``, ``"failed"``, or ``"refused"`` with ``last_error`` saying why).

Non-blocking use (a caller that pulls events itself and hands them to ``handle_event()``):
``begin_motion_async(execute=False)`` plans without moving (a pose target sends its ``ik_request`` first; its
answer sends the plan request) and ``plan_result()`` reads the outcome; ``execute(trajectory, wait=False)`` runs a
trajectory and ``execution_result()`` reads its end; ``stop(wait=False)`` and ``release(wait=False)`` send their
request and return at once. IK answers carry no request id, so the group keeps the ``ik_request``s it sent in
order and gives each answer to the oldest one still open; this assumes the IK node answers in order, with exactly
one ``ik_status`` per request (and an ``ik_solution`` after a success). An answer to a request that was given up
(its pose motion stopped or replaced by a newer motion, or a ``compute_ik`` that timed out) changes nothing, and a
request still unanswered after ``IK_ANSWER_TIMEOUT_S`` is presumed lost and forgotten. ``ik_status`` and
``ik_solution`` come on two inputs, which can arrive out of order. The matcher then fails closed: a misplaced
answer is ignored or ends the pose motion as failed, and a solution handed to the wrong request is caught by the
caller's end check (``arm_command``: the plan's tool point within 1 cm of the requested position), which guards
the position only.

Usage:
    from dora_moveit.workflow.move_group import MoveGroup

    group = MoveGroup("arm")
    group.set_named_target("home")
    group.go(wait=True)
    group.go([1.57, -0.5, 0.0, 0.0, 0.0, 0.5, 0.0], wait=True)
    group.stop()          # True once the adapter confirms the arm is still
    group.shutdown()
"""

import json
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

import numpy as np
import pyarrow as pa
from dora import Node
from dora_moveit.config import load_config
from dora_moveit.controller.state_input import StateInput, require_description
from dora_moveit.workflow.gripper_requests import GripperRequests

CONNECT_TIMEOUT_S = 30.0  # wait for the first valid arm_joint_state
IK_ANSWER_TIMEOUT_S = 5.0  # an ik_request still unanswered after this is presumed lost

_request_id_lock = threading.Lock()
_last_issued_request_id = -1


# --------------- Helpers --------------- #

def _encode_json(data: dict) -> pa.Array:
    """Encode a dict as JSON bytes into a PyArrow uint8 array."""
    raw = json.dumps(data).encode("utf-8")
    return pa.array(list(raw), type=pa.uint8())


def _decode_json(value) -> dict:
    """Decode a dora PyArrow value (uint8 bytes) into a dict."""
    if hasattr(value, "to_pylist"):
        raw = bytes(value.to_pylist())
    elif hasattr(value, "to_numpy"):
        raw = bytes(value.to_numpy())
    else:
        raw = bytes(value)
    return json.loads(raw.decode("utf-8"))


def _next_request_id() -> int:
    """A new plan request id: above every id issued before in this process (any MoveGroup) and at least the wall
    clock in microseconds, so an app restarted within the same dataflow stays above the ids it sent before (the
    executor never runs an id at or below one a stop cancelled). Across restarts this holds only while the wall
    clock does not step back."""
    global _last_issued_request_id
    with _request_id_lock:
        _last_issued_request_id = max(_last_issued_request_id + 1, time.time_ns() // 1000)
        return _last_issued_request_id


@dataclass
class IkRequest:
    """One ik_request sent and not fully answered yet: ``sent`` (the group's clock), ``wanted`` (False once the
    motion or compute_ik that sent it gave it up: its answer then changes nothing), ``status_ok`` (None until its
    ik_status arrives; True after a success, while its ik_solution is still to come)."""
    sent: float
    wanted: bool = True
    status_ok: Optional[bool] = None


# --------------- MoveGroup --------------- #

class MoveGroup(GripperRequests):
    """High-level motion planning interface for dora-moveit.

    Wraps a dora Node and provides synchronous, blocking methods
    similar to ROS MoveIt's MoveGroupCommander.

    All dora operations run on a single thread via polling loops
    inside each blocking method.
    """

    def __init__(self, group_name: str = "arm", node=None):
        """``group_name``: the description chain this group moves when it names one; otherwise the
        description's first chain (the one the config's limits and named poses describe)."""
        self._group_name = group_name
        description = require_description("MoveGroup")
        self._config = load_config()
        self._num_joints = self._config.NUM_JOINTS
        self._state_input = StateInput.from_description(description, "MoveGroup")
        chains = list(self._state_input.spec)
        self._chain = group_name if group_name in chains else chains[0]

        # Planner settings
        self._planner_id = "rrt_connect"
        self._planning_time = 5.0

        # Target state
        self._target_joints = None
        self._target_pose = None

        # Custom named poses (on top of config defaults)
        self._custom_poses = {}

        # Current robot state
        self._current_joints = None

        # Execution tracking
        self._expected_exec_count = 0
        self._pending_request_id = None  # the plan request whose plan_status and trajectory this group waits for
        self._last_request_id = None  # the newest request id sent (plan or trajectory); stop() cancels up to it
        self._exec_request_id: Optional[int] = None  # the motion whose execution this group waits for

        self.last_error = ""  # why the last Cartesian or relative move failed
        self._dls = None  # the Cartesian-path solver, created on first use

        # IK requests sent and not fully answered yet, oldest first (IK answers carry no request id)
        self._ik_inflight: Deque[IkRequest] = deque()
        self._pose_ik_request: Optional[IkRequest] = None  # the one of the pose motion still waiting for its IK
        self._clock = time.monotonic  # the clock of IkRequest.sent

        # Dora node (single-threaded access only). Accept an injected node so an
        # external owner (e.g. a SPEC vendor node) can share one Node per process.
        self._node = node if node is not None else Node()
        self._stopped = False

        # Wait for first joint state
        print("[MoveGroup] Waiting for robot connection...")
        deadline = time.time() + CONNECT_TIMEOUT_S
        while self._current_joints is None and time.time() < deadline and not self._stopped:
            self._poll_events(timeout=0.5)

        if self._current_joints is None:
            why = f" (last message refused: {self._state_input.last_error})" if self._state_input.last_error else ""
            raise RuntimeError(f"Timed out waiting for arm_joint_state from the arm adapter{why}")
        print(f"[MoveGroup] Connected. Joints: {np.round(self._current_joints, 2)}")

    # ==================== Internal event polling ==================== #

    def _poll_events(self, timeout=0.1):
        """Poll one dora event and dispatch it. Returns the event or None."""
        try:
            event = self._node.next(timeout=timeout)
        except Exception:
            return None

        if event is None:
            return None
        self.handle_event(event)
        return event

    @property
    def is_stopped(self) -> bool:
        """Whether Dora requested a stop or this group was shut down."""
        return self._stopped

    def handle_event(self, event):
        """Dispatch one already-pulled dora event to the right handler.

        Public so an external owner of the shared node (e.g. a SPEC vendor node)
        can feed MoveGroup the non-cmd_request events it pulls from node.next().
        """
        if event.get("type") == "STOP":
            self._stopped = True
            return
        if event.get("type") != "INPUT":
            return

        event_id = event["id"]
        try:
            if event_id == "arm_joint_state":
                self._handle_arm_joint_state(event)
            elif event_id == "gate_status":
                self._handle_gate_status(event)
            elif event_id == "plan_status":
                self._handle_plan_status(event)
            elif event_id == "trajectory":
                self._handle_trajectory(event)
            elif event_id == "execution_status":
                self._handle_execution_status(event)
            elif event_id == "ik_solution":
                self._handle_ik_solution(event)
            elif event_id == "ik_status":
                self._handle_ik_status(event)
            elif event_id == "command_result":
                self._handle_command_result(event)
        except Exception as e:
            print(f"[MoveGroup] Error handling {event_id}: {e}")

    def _poll_until(self, condition_fn, timeout, poll_interval=0.05):
        """Poll events until condition_fn() returns True or timeout expires.
        Returns True if condition was met, False on timeout."""
        deadline = time.time() + timeout
        while time.time() < deadline and not self._stopped:
            self._poll_events(timeout=min(poll_interval, deadline - time.time()))
            if condition_fn():
                return True
        return condition_fn()

    # ---- Event handlers (update internal state) ---- #

    def _handle_arm_joint_state(self, event):
        positions = self._state_input.read(event["value"])
        if positions is not None:  # a refused message keeps the last good state
            self._current_joints = positions[self._chain]

    # Plan/trajectory/execution state for current operation
    _plan_done = False
    _plan_success = False
    _plan_message = ""
    _plan_reason = ""  # why the last plan failed: the IK node's reason, "plan_failed" or "stopped"
    _plan_trajectory = None
    _exec_done = False
    _exec_success = False
    _pending_pose_plan = False  # async IK in flight; plan fires on ik_solution
    _pending_execute = True  # the execute flag of the motion whose IK or plan is pending
    _ik_done = False
    _ik_success = False
    _ik_solution = None
    _ik_message = ""
    _ik_reason = ""  # the IK node's reason for the last IK failure ("ik_no_solution" when it gave none)
    _scene_done = False
    _scene_success = False

    def _other_request(self, ids) -> bool:
        """A plan_status or trajectory that answers another request than the pending one (a late answer to an
        earlier request): it carries a request_id that is not ours. One without an id is taken as ours."""
        rid = ids.get("request_id")
        return rid is not None and rid != self._pending_request_id

    def _handle_plan_status(self, event):
        status = _decode_json(event["value"])
        if self._other_request(status):
            return
        self._plan_success = status.get("success", False)
        self._plan_message = status.get("message", status.get("error", ""))
        if not self._plan_success:
            self._plan_reason = "plan_failed"
            self._plan_done = True

    def _handle_trajectory(self, event):
        if self._other_request(event.get("metadata") or {}):
            return
        value = event["value"]
        if hasattr(value, "to_numpy"):
            traj_flat = value.to_numpy()
        else:
            traj_flat = np.frombuffer(value, dtype=np.float32)

        n_joints = self._num_joints
        n_waypoints = len(traj_flat) // n_joints

        if n_waypoints > 0:
            try:
                waypoints = traj_flat.reshape(n_waypoints, n_joints)
                self._plan_trajectory = [waypoints[i] for i in range(n_waypoints)]
                self._plan_success = True
                self._plan_done = True
                # Note: do NOT increment _expected_exec_count here.
                # _send_plan_request increments it for a request that executes.
            except Exception as e:
                print(f"[MoveGroup] Error reshaping trajectory: {e}")

    def _handle_execution_status(self, event):
        if self._pending_pose_plan and self._pending_execute:
            # A pose motion still waiting for its IK has sent nothing to the executor: a status now is about an
            # earlier motion (the executor repeats its last status every tick) and must not end this one. A
            # plan-only motion leaves the wait for an earlier execution alone.
            return
        status = _decode_json(event["value"])
        exec_count = status.get("execution_count", 0)
        is_executing = status.get("is_executing", True)

        if self._exec_request_id is not None and status.get("request_id") is not None:
            # The executor says which request it ran last: only ours ends the wait. A cancelled or failed plan,
            # which the executor never counts, does not stall the next motion.
            done = status["request_id"] == self._exec_request_id and not is_executing
        else:
            # No id to match (an executor without request ids, or a trajectory that carried none): count.
            done = exec_count >= self._expected_exec_count and not is_executing
        if done:
            # success only when the executor says so and the execution ended as succeeded (measured arrival)
            self._exec_success = status.get("success") is True and status.get("state", "succeeded") == "succeeded"
            self._exec_done = True

    def _handle_ik_solution(self, event):
        request = self._take_ik_solution()
        if request is None or not request.wanted:
            return  # an answer to a request given up, or to none
        value = event["value"]
        if hasattr(value, "to_numpy"):
            solution = value.to_numpy()
        else:
            solution = np.frombuffer(value, dtype=np.float32)

        if len(solution) >= self._num_joints:
            self._ik_solution = solution[:self._num_joints].copy()
            self._ik_success = True
            self._ik_done = True
            if request is self._pose_ik_request:
                self._pose_ik_request = None
                self._pending_pose_plan = False
                self._target_joints = np.asarray(self._ik_solution, dtype=float)
                self._target_pose = None
                self._send_plan_request(execute=self._pending_execute)

    def _drop_pending_motion(self, kind: str) -> None:
        """Called by stop() / estop() before their request: the motion this group still waits for ends here, not
        succeeded. A pose motion still waiting for its IK ends as a failed plan and its late IK answer changes
        nothing. A plan still in the planner (plan-only or not) ends as a failed plan too (the executor drops the
        cancelled id and never reports it), and a late plan_status or trajectory for it is ignored. Such a plan
        fails with reason "stopped"; a plan that already arrived keeps its result. The execution ends as not
        succeeded only when one is awaited or the dropped motion was going to execute."""
        waiting_ik = self._pending_pose_plan
        planning = self._pending_request_id is not None and not self._plan_done
        ends_execution = (self._exec_request_id is not None and not self._exec_done) or (
            waiting_ik and self._pending_execute)
        if not (waiting_ik or planning or ends_execution):
            return
        if not self._plan_done:
            self._plan_success = False
            self._plan_message = f"stopped by {kind}" + (" while waiting for IK" if waiting_ik else "")
            self._plan_reason = "stopped"
            self._plan_done = True
        self._abandon_pending_ik()
        self._pending_request_id = None  # a late answer to the dropped plan is not ours
        if ends_execution:
            self._exec_success = False
            self._exec_done = True

    def _abandon_pending_ik(self) -> None:
        """Give up the pose motion still waiting for its IK (stopped, or replaced by a newer motion): its IK
        answer, when it comes, changes nothing."""
        if self._pose_ik_request is not None:
            self._pose_ik_request.wanted = False
            self._pose_ik_request = None
        self._pending_pose_plan = False

    def _expire_ik_requests(self) -> None:
        """Forget the IK requests unanswered for longer than IK_ANSWER_TIMEOUT_S: presumed lost, so a lost
        answer cannot shift every later one onto the wrong request."""
        now = self._clock()
        while self._ik_inflight and now - self._ik_inflight[0].sent > IK_ANSWER_TIMEOUT_S:
            self._ik_inflight.popleft()

    def _send_ik_request(self, data) -> IkRequest:
        """Send an ik_request (float32 values) and keep it until it is answered."""
        self._expire_ik_requests()
        request = IkRequest(sent=self._clock())
        self._ik_inflight.append(request)
        self._node.send_output("ik_request", pa.array(np.asarray(data, dtype=np.float32), type=pa.float32()))
        return request

    def _take_ik_status(self, success: bool) -> Optional[IkRequest]:
        """The request an ik_status answers: the oldest without a status. A failure ends it; after a success it
        waits for its ik_solution."""
        self._expire_ik_requests()
        for i, request in enumerate(self._ik_inflight):
            if request.status_ok is None:
                if success:
                    request.status_ok = True
                else:
                    del self._ik_inflight[i]
                return request
        return None

    def _take_ik_solution(self) -> Optional[IkRequest]:
        """The request an ik_solution answers, which it ends: the oldest whose status was not a failure (also one
        with no status yet: a solution sent without a status before it is still matched)."""
        self._expire_ik_requests()
        for i, request in enumerate(self._ik_inflight):
            if request.status_ok is not False:
                del self._ik_inflight[i]
                return request
        return None

    def _handle_ik_status(self, event):
        status = _decode_json(event["value"])
        success = bool(status.get("success", False))
        request = self._take_ik_status(success)
        if request is None or not request.wanted or success:
            return
        reason = status.get("reason")
        self._ik_reason = reason if isinstance(reason, str) and reason else "ik_no_solution"
        self._ik_success = False
        self._ik_message = status.get("message", "IK failed")
        self._ik_done = True
        if request is self._pose_ik_request:
            self._pose_ik_request = None
            self._pending_pose_plan = False
            self._plan_success = False
            self._plan_message = self._ik_message or "IK failed for pose target"
            self._plan_reason = self._ik_reason
            self._plan_done = True

    def _handle_command_result(self, event):
        try:
            result = _decode_json(event["value"])
            self._scene_success = result.get("success", False)
        except Exception:
            self._scene_success = False
        self._scene_done = True

    # ==================== Joint-space motion ==================== #

    def _send_plan_request(self, execute: bool = True) -> int:
        """Build and send a plan_request for the current _target_joints; returns its request id.

        Shared by the blocking go(), the non-blocking begin_motion_async() and plan() (``execute=False``: the
        executor ignores the planner's trajectory). The caller is responsible for resetting the plan flags first; a
        request that executes starts a new wait for its execution here.
        """
        self._abandon_pending_ik()  # a pose motion still waiting for its IK is abandoned
        rid = _next_request_id()
        self._pending_request_id = rid
        self._last_request_id = rid
        self._pending_execute = execute
        if execute:
            self._exec_request_id = rid
            self._expected_exec_count += 1
            self._exec_done = False
            self._exec_success = False
        request = {
            "start": np.asarray(self._current_joints, dtype=float).tolist(),
            "goal": np.asarray(self._target_joints, dtype=float).tolist(),
            "planner": self._planner_id,
            "max_time": self._planning_time,
            "request_id": rid,
            "execute": execute,
        }
        self._node.send_output("plan_request", _encode_json(request))
        return rid

    def begin_motion_async(self, joint_goal=None, execute: bool = True) -> None:
        """Non-blocking motion: fire the plan (and IK first for pose targets) and
        return immediately — never re-enters node.next(). Completion is observed
        with plan_result() and execution_result() (the _plan_*/_exec_* flags) as
        events arrive through handle_event().

        ``execute=False`` plans only: the plan request carries ``execute: false``,
        nothing runs, and the execution flags are left alone.

        For a pose target the IK solve is deferred too: ik_request is sent now and
        _handle_ik_solution fires the plan_request when the solution arrives; an IK
        failure latches _plan_done/_plan_success=False so callers see "failed".
        A pose motion of an earlier call still waiting for its IK is abandoned: its
        IK answer sends no plan.

        Single-in-flight is the caller's responsibility: calling this again before
        the prior motion completes resets state and is not self-protected (the
        runtime enforces single-in-flight one layer up).
        """
        if joint_goal is not None:
            self.set_joint_value_target(joint_goal)
        if self._current_joints is None:
            raise RuntimeError("No joint state received yet.")

        self._abandon_pending_ik()
        self._pending_execute = execute
        # Reset operation state (mirrors go()).
        self._plan_done = False
        self._plan_success = False
        self._plan_trajectory = None
        self._plan_message = ""
        self._plan_reason = ""
        if execute:
            self._exec_done = False
            self._exec_success = False

        if self._target_joints is None and self._target_pose is not None:
            # Async IK: the ik_solution callback will fire the plan_request.
            self._ik_done = False
            self._ik_success = False
            self._ik_solution = None
            self._ik_message = ""
            self._ik_reason = ""
            self._pending_pose_plan = True
            self._pending_request_id = None  # no plan is ours until the IK answers
            self._pose_ik_request = self._send_ik_request(self._target_pose)
            return

        if self._target_joints is None:
            raise RuntimeError(
                "No target set. Call set_joint_value_target() or "
                "set_named_target() first."
            )
        self._send_plan_request(execute=execute)

    def go(self, joint_goal=None, wait=True, timeout=30.0):
        """Plan and execute motion to a joint-space goal.

        Args:
            joint_goal: 7-element list/array of target joint angles (rad).
                        If None, uses previously set target.
            wait: If True, block until execution completes.
            timeout: Max seconds to wait.

        Returns:
            True if motion completed successfully, False on failure/timeout.
        """
        if joint_goal is not None:
            self.set_joint_value_target(joint_goal)

        # If a pose target was set (not joint target), solve IK first
        if self._target_joints is None and self._target_pose is not None:
            solution = self.compute_ik(self._target_pose)
            if solution is None:
                print("[MoveGroup] IK failed for pose target")
                return False
            self._target_joints = np.array(solution)
            self._target_pose = None

        if self._target_joints is None:
            raise RuntimeError("No target set. Call set_joint_value_target() or set_named_target() first.")

        if self._current_joints is None:
            raise RuntimeError("No joint state received yet.")

        # Reset operation state
        self._plan_done = False
        self._plan_success = False
        self._plan_trajectory = None
        self._plan_message = ""
        self._plan_reason = ""
        self._exec_done = False
        self._exec_success = False
        # Increment exec count + send plan request (planner forwards trajectory
        # to the executor via the dataflow).
        self._send_plan_request(execute=True)

        if not wait:
            return True

        # Wait for planning
        deadline = time.time() + timeout
        plan_timeout = self._planning_time + 5.0
        if not self._poll_until(lambda: self._plan_done, timeout=plan_timeout):
            if not self._stopped:
                print("[MoveGroup] Planning timed out")
            return False

        if not self._plan_success:
            print(f"[MoveGroup] Planning failed: {self._plan_message}")
            return False

        # Wait for execution (use remaining time from overall timeout)
        exec_timeout = max(deadline - time.time(), 10.0)
        if not self._poll_until(lambda: self._exec_done, timeout=exec_timeout):
            if not self._stopped:
                print("[MoveGroup] Execution timed out")
            return False

        return self._exec_success

    def set_joint_value_target(self, joint_values):
        """Set joint-space target for the next go() call."""
        joint_values = np.asarray(joint_values, dtype=float)
        if len(joint_values) != self._num_joints:
            raise ValueError(f"Expected {self._num_joints} joints, got {len(joint_values)}")

        lower = self._config.JOINT_LOWER_LIMITS
        upper = self._config.JOINT_UPPER_LIMITS
        for i, (v, lo, hi) in enumerate(zip(joint_values, lower, upper)):
            if v < lo or v > hi:
                raise ValueError(f"Joint {i} value {v:.3f} outside limits [{lo:.3f}, {hi:.3f}]")

        self._target_joints = joint_values.copy()
        self._target_pose = None

    def set_named_target(self, name):
        """Set target to a named pose ('home', 'safe', 'zero', or custom)."""
        if name in self._custom_poses:
            self._target_joints = self._custom_poses[name].copy()
        elif name in self._config.NAMED_POSES:
            self._target_joints = self._config.NAMED_POSES[name].copy()
        else:
            available = list(self._config.NAMED_POSES.keys()) + list(self._custom_poses.keys())
            raise KeyError(f"Unknown pose '{name}'. Available: {available}")
        self._target_pose = None

    def remember_joint_values(self, name, values=None):
        """Store current (or given) joint values under a name."""
        if values is None:
            values = self.get_current_joint_values()
        self._custom_poses[name] = np.asarray(values, dtype=float).copy()

    # stop(wait=True, timeout=3.0) -> bool, estop(reason), release(timeout=3.0, wait=True) -> bool and
    # gate_status(): see GateRequests.
    # stop() and estop() cancel every motion this group asked for before them (they carry cancel_through =
    # _last_request_id): a plan still in the planner (go(wait=False)) or a trajectory from execute() that has not
    # reached the executor never runs, even when it arrives after the stop was answered. The motion the group
    # still waits for ends at once as not succeeded (_drop_pending_motion): a pose motion of begin_motion_async()
    # still waiting for its IK, or one whose plan is still in the planner, ends as a failed plan.

    # ==================== Pose-space motion ==================== #

    def set_pose_target(self, pose):
        """Set end-effector pose target (IK solved on go() or begin_motion_async()).

        Args:
            pose: [x,y,z] (position only), [x,y,z,r,p,y] (6D) or [x,y,z,qw,qx,qy,qz] (7D). With 3 values the
                ik_request carries the position only: the default ``dls`` solver keeps the tool's current
                orientation; with ``tracik``, ``de`` or ``simple`` the orientation is free.
        """
        pose = np.asarray(pose, dtype=float)
        if len(pose) not in (3, 6, 7):
            raise ValueError(f"Pose must have 3, 6 or 7 values, got {len(pose)}")
        self._target_pose = pose.copy()
        self._target_joints = None

    def clear_pose_targets(self):
        """Clear any previously set pose or joint targets."""
        self._target_pose = None
        self._target_joints = None

    def compute_ik(self, pose, seed=None, timeout=5.0):
        """Compute inverse kinematics without planning/executing.

        ``pose`` takes 3 (position only), 6 or 7 values, as set_pose_target(). ``seed`` (joint values) goes with
        a 6-value pose; a 7-value pose is sent without it, and a 3-value pose with a seed raises ValueError (the
        IK node has no message for it).

        Returns:
            List of joint angles, or None if IK failed.
        """
        pose = np.asarray(pose, dtype=np.float32)

        if seed is not None:
            if len(pose) == 3:
                raise ValueError("a seed needs a 6- or 7-value pose")
            seed = np.asarray(seed, dtype=np.float32)
            if len(pose) == 6:
                data = np.concatenate([pose, seed])
            else:
                data = pose
        else:
            data = pose

        self._ik_done = False
        self._ik_success = False
        self._ik_solution = None

        request = self._send_ik_request(data)

        if not self._poll_until(lambda: self._ik_done, timeout=timeout):
            request.wanted = False  # its answer, should it still come, is not taken by a later request
            if not self._stopped:
                print("[MoveGroup] IK timed out")
            return None

        if self._ik_success and self._ik_solution is not None:
            return self._ik_solution.tolist()
        return None

    def compute_fk(self, joint_values=None):
        """Compute forward kinematics locally.

        Returns:
            Tuple of (position_xyz, rotation_3x3).
        """
        from dora_moveit.ik_solver.ik_op import NumericalIKSolver
        solver = NumericalIKSolver(self._num_joints)
        if joint_values is None:
            joint_values = self.get_current_joint_values()
        return solver.forward_kinematics(np.asarray(joint_values))

    # ==================== Cartesian path planning ==================== #

    def _dls_solver(self):
        """The group's damped-least-squares solver, created on first use from its config."""
        if self._dls is None:
            from dora_moveit.ik_solver.dls import DLSIKSolver
            self._dls = DLSIKSolver(config=self._config)
        return self._dls

    def compute_cartesian_path(self, waypoints, eef_step=0.01, jump_threshold=0.0, max_joint_step_rad=0.2):
        """Plan a Cartesian path through a list of waypoints.

        Moves the tool in straight steps from the current pose through each waypoint, solving IK at each
        step from the previous step's joints. The path ends early when a step has no solution or when a
        step changes a joint by more than ``max_joint_step_rad`` (the reason is left in ``last_error``).
        The steps of a segment are counted from its position distance only (no angular stepping): a waypoint
        that only turns the tool is one step and may end the path as "joint_jump".

        Args:
            waypoints: List of poses, each [x,y,z] (orientation held), [x,y,z,roll,pitch,yaw] or
                [x,y,z,qw,qx,qy,qz]; orientation is interpolated along each segment.
            eef_step: Max distance (meters) between interpolated points.
            jump_threshold: Reserved for ROS compatibility (unused).
            max_joint_step_rad: Largest joint change allowed in one step: a positive number (inf turns the guard
                off); NaN, zero or a negative value plans nothing ("bad_params").

        Returns:
            Tuple of (trajectory, fraction):
                trajectory: List of joint configs (list of lists).
                fraction: Float 0.0-1.0 indicating how much of the path succeeded.
        """
        path = self._cartesian_path(waypoints, eef_step, max_joint_step_rad)
        return path.trajectory, path.fraction

    def _cartesian_path(self, waypoints, eef_step, max_joint_step_rad):
        from dora_moveit.workflow.cartesian import cartesian_path

        if self._current_joints is None:
            raise RuntimeError("No joint state received yet.")
        solver = self._dls_solver()
        path = cartesian_path(solver.fk, solver, np.asarray(self._current_joints, dtype=float), waypoints,
                              eef_step=eef_step, max_joint_step_rad=max_joint_step_rad)
        self.last_error = path.reason
        return path

    def plan_relative_path(self, dx, dy, dz, max_relative_step_m=0.10, eef_step=0.01, max_joint_step_rad=0.2):
        """Plan a straight move of (dx, dy, dz) metres in the base frame, holding the tool orientation.

        Refusals ("bad_params" for a non-finite move, or a ``max_relative_step_m``, ``eef_step`` or
        ``max_joint_step_rad`` that is not a positive number, NaN included; "step_too_long" past
        ``max_relative_step_m``) return the start with fraction 0.0 and set ``last_error``. An infinite limit
        turns that limit off. A zero move returns the start with fraction 1.0.
        """
        from dora_moveit.workflow.cartesian import CartesianPath

        if self._current_joints is None:
            raise RuntimeError("No joint state received yet.")
        start = np.asarray(self._current_joints, dtype=float)
        delta = np.array([dx, dy, dz], dtype=float)
        positive = max_relative_step_m > 0 and eef_step > 0 and max_joint_step_rad > 0  # False for NaN
        if not (np.all(np.isfinite(delta)) and positive):
            self.last_error = "bad_params"
            return CartesianPath([start.tolist()], 0.0, "bad_params", 0.0)
        length = float(np.linalg.norm(delta))
        if length > max_relative_step_m:
            self.last_error = "step_too_long"
            return CartesianPath([start.tolist()], 0.0, "step_too_long", 0.0)
        if length == 0.0:
            self.last_error = ""
            return CartesianPath([start.tolist()], 1.0, "", 0.0)
        position, _ = self._dls_solver().fk.compute_fk(start)
        return self._cartesian_path([list(np.asarray(position, dtype=float) + delta)], eef_step,
                                    max_joint_step_rad)

    def shift_pose_target(self, dx, dy, dz, wait=True, timeout=30.0, max_relative_step_m=0.10):
        """Move the tool by (dx, dy, dz) metres in the base frame (usually x forward, y left, z up), orientation
        held. The move is planned and run here: no go() is needed afterwards.

        Returns True when the move was executed (or was zero); False when it was refused, could not be
        planned, or failed to execute. ``last_error`` says why ("" after a success).
        """
        path = self.plan_relative_path(dx, dy, dz, max_relative_step_m=max_relative_step_m)
        if path.fraction < 1.0:
            self.last_error = path.reason
            return False
        if len(path.trajectory) < 2:
            self.last_error = ""
            return True
        if not self.execute(path.trajectory, wait=wait, timeout=timeout):
            self.last_error = "execution_failed"
            return False
        self.last_error = ""
        return True

    def _send_trajectory_to_executor(self, trajectory):
        """Send a joint trajectory directly to the executor.

        Used by execute() for every trajectory (from plan() or compute_cartesian_path()). Sends the
        trajectory as a flat float32 array (same format as the planner output) on the
        'cartesian_trajectory' output, which must be connected to the trajectory executor's
        'cartesian_trajectory' input in the dataflow YAML. The metadata carries a fresh request_id, so
        a stop() sent before it reaches the executor cancels it.
        """
        if not trajectory:
            return

        self._abandon_pending_ik()  # a pose motion still waiting for its IK is abandoned
        traj_flat = np.array(trajectory, dtype=np.float32).flatten()
        rid = _next_request_id()
        self._last_request_id = rid
        self._exec_request_id = rid
        self._expected_exec_count += 1
        self._exec_done = False
        self._exec_success = False
        self._node.send_output(
            "cartesian_trajectory",
            pa.array(traj_flat, type=pa.float32()),
            {"num_waypoints": len(trajectory), "num_joints": self._num_joints, "request_id": rid},
        )

    # ==================== Plan / Execute separately ==================== #

    def plan(self, joint_goal=None, timeout=10.0):
        """Plan a trajectory without executing.

        The plan_request carries ``execute: false``: the executor ignores the planner's trajectory. Pass
        the result to execute() to run it.

        Returns:
            Tuple of (success: bool, trajectory: list[list[float]]).
        """
        if joint_goal is not None:
            self.set_joint_value_target(joint_goal)

        if self._target_joints is None:
            raise RuntimeError("No target set.")

        if self._current_joints is None:
            raise RuntimeError("No joint state received.")

        self._plan_done = False
        self._plan_trajectory = None
        self._plan_success = False
        self._send_plan_request(execute=False)

        if not self._poll_until(lambda: self._plan_done, timeout=timeout):
            return False, []

        if self._plan_success and self._plan_trajectory:
            return True, [wp.tolist() for wp in self._plan_trajectory]
        return False, []

    def execute(self, trajectory, wait=True, timeout=30.0):
        """Execute a trajectory (from plan() or compute_cartesian_path()).

        Sends it to the executor on the 'cartesian_trajectory' output, with a fresh request id.

        Args:
            trajectory: The trajectory (list of joint configs).
            wait: If True, block until execution completes.
            timeout: Max seconds to wait.

        Returns:
            True if execution completed successfully.
        """
        if not trajectory:
            return False

        self._send_trajectory_to_executor(trajectory)

        if not wait:
            return True

        if not self._poll_until(lambda: self._exec_done, timeout=timeout):
            print("[MoveGroup] Execution timed out")
            return False
        return self._exec_success

    def plan_result(self) -> Optional[Tuple[bool, List[List[float]], str]]:
        """The outcome of the last plan request, without waiting.

        None while its IK or plan is pending, or when none was asked. ``(True, trajectory, "")`` once the plan
        arrived; ``(False, [], reason)`` when it failed: the IK node's ``ik_status.reason`` (``"ik_no_solution"``
        when it gave none), ``"plan_failed"`` (the planner failed) or ``"stopped"`` (stop() or estop() dropped it).
        """
        if not self._plan_done:
            return None
        if self._plan_success and self._plan_trajectory is not None:
            return True, [np.asarray(wp, dtype=float).tolist() for wp in self._plan_trajectory], ""
        return False, [], self._plan_reason or "plan_failed"

    def execution_result(self) -> Optional[bool]:
        """Whether the execution this group waits for succeeded, without waiting: None while it runs, or when
        none was asked."""
        return self._exec_success if self._exec_done else None

    # ==================== State queries ==================== #

    def get_current_joint_values(self):
        """Get current joint positions as a list."""
        if self._current_joints is None:
            return [0.0] * self._num_joints
        return self._current_joints.tolist()

    def get_current_pose(self):
        """Get current end-effector pose via FK."""
        return self.compute_fk()

    def get_named_targets(self):
        """Return list of available named target names."""
        names = list(self._config.NAMED_POSES.keys())
        names.extend(k for k in self._custom_poses if k not in names)
        return names

    # ==================== Planner config ==================== #

    def set_planner_id(self, planner_id):
        """Set planning algorithm for the ompl planner: 'rrt_connect' (default) or 'rrt'.

        The planner refuses any other name: the plan fails with "unsupported planner"."""
        self._planner_id = planner_id

    def set_planning_time(self, seconds):
        """Set max planning time in seconds."""
        self._planning_time = float(seconds)

    # ==================== Scene access ==================== #

    def get_planning_scene_interface(self):
        """Get PlanningSceneInterface for adding/removing obstacles."""
        return PlanningSceneInterface(self)

    # ==================== Lifecycle ==================== #

    def shutdown(self):
        """Shut down MoveGroup."""
        self._stopped = True
        print("[MoveGroup] Shutdown complete")


# --------------- PlanningSceneInterface --------------- #

class PlanningSceneInterface:
    """Interface for modifying the planning scene (obstacles).

    Obtained via MoveGroup.get_planning_scene_interface().
    """

    def __init__(self, move_group: MoveGroup):
        self._mg = move_group

    def _send_command(self, command: dict, timeout: float = 5.0) -> bool:
        self._mg._scene_done = False
        self._mg._scene_success = False
        self._mg._node.send_output("scene_command", _encode_json(command))
        self._mg._poll_until(lambda: self._mg._scene_done, timeout=timeout)
        return self._mg._scene_success

    def add_box(self, name, position, size, color=None):
        """Add a box obstacle. position=[x,y,z], size=[sx,sy,sz]."""
        obj = {"name": name, "type": "box", "position": list(position), "dimensions": list(size)}
        if color:
            obj["color"] = list(color)
        return self._send_command({"action": "add", "object": obj})

    def add_sphere(self, name, position, radius, color=None):
        """Add a sphere obstacle."""
        obj = {"name": name, "type": "sphere", "position": list(position), "radius": float(radius)}
        if color:
            obj["color"] = list(color)
        return self._send_command({"action": "add", "object": obj})

    def add_cylinder(self, name, position, radius, height, color=None):
        """Add a cylinder obstacle."""
        obj = {"name": name, "type": "cylinder", "position": list(position),
               "radius": float(radius), "height": float(height)}
        if color:
            obj["color"] = list(color)
        return self._send_command({"action": "add", "object": obj})

    def remove_world_object(self, name):
        """Remove an obstacle by name."""
        return self._send_command({"action": "remove", "object_name": str(name)})

    def clear(self):
        """Remove all objects from the scene."""
        return self._send_command({"action": "clear"})

    def attach_object(self, name, link="link7"):
        """Attach a world object to a robot link."""
        return self._send_command({"action": "attach", "object_name": str(name), "link": str(link)})

    def detach_object(self, name):
        """Detach an object from the robot."""
        return self._send_command({"action": "detach", "object_name": str(name)})
