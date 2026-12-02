"""Execute planned joint waypoints on an LM3 or in Lebai L-Master."""

import json
import math
import os

import pyarrow as pa
from dora import Node

from lebai_demo.config.lm3 import LM3Config


def publish_joint_state(node, arm):
    positions = arm.get_kin_data()["actual_joint_pose"]
    node.send_output("joint_positions", pa.array(positions, type=pa.float32()))


def execute_trajectory(event, arm, acceleration, velocity):
    points = event["value"].to_numpy().reshape(-1, LM3Config.NUM_JOINTS)
    metadata = event.get("metadata", {})
    lower, upper = LM3Config.get_joint_limits()
    # The planner sends float32, so an exact limit may round outward in transit.
    within_limits = (lower.astype(points.dtype) <= points) & (points <= upper.astype(points.dtype))
    if (len(points) == 0
            or metadata.get("num_waypoints", len(points)) != len(points)
            or metadata.get("num_joints", LM3Config.NUM_JOINTS) != LM3Config.NUM_JOINTS
            or not within_limits.all()):
        raise ValueError("Expected a non-empty trajectory of valid six-joint waypoints")

    for point in points:
        target = LM3Config.clip_to_limits(point).tolist()
        move_id = arm.movej(target, acceleration, velocity, t=0, r=0)
        if not move_id:
            raise RuntimeError("Lebai controller rejected a joint waypoint")

        state = None
        try:
            # Let the Dora loop handle STOP and publish state while the arm moves.
            while state != "FINISHED":
                yield
                state = arm.get_motion_state(move_id)
                if state not in ("WAIT", "RUNNING", "FINISHED"):
                    raise RuntimeError(f"Lebai motion {move_id} reported {state}")
        finally:
            if state != "FINISHED":
                arm.stop_move()


def run(node, arm, acceleration, velocity):
    execution_count = 0
    active = None
    publish_joint_state(node, arm)
    try:
        for event in node:
            event_type = event["type"]
            input_id = event.get("id")
            if event_type == "STOP" or input_id == "capture_done":
                return
            if event_type != "INPUT":
                continue
            if input_id == "tick":
                publish_joint_state(node, arm)
            elif input_id == "trajectory":
                if active is not None:
                    raise RuntimeError("Received a new LM3 trajectory during active motion")
                execution_count += 1
                active = execute_trajectory(event, arm, acceleration, velocity)
            else:
                continue
            if active is None:
                continue

            status = {"execution_count": execution_count, "is_executing": False}
            try:
                next(active)
            except StopIteration:
                # Refresh after observing completion so the next plan starts here.
                publish_joint_state(node, arm)
                status["success"] = True
            except Exception as exc:
                print(f"[LM3] Trajectory {execution_count} failed: {exc}", flush=True)
                status.update(success=False, error=str(exc))
            else:
                continue

            active = None
            encoded = json.dumps(status).encode("utf-8")
            node.send_output("execution_status", pa.array(list(encoded), type=pa.uint8()))
    finally:
        if active is not None:
            active.close()


def main():
    import lebai_sdk

    simulation = os.environ["LEBAI_SIMULATION"].lower() == "true"
    ip = os.getenv("LEBAI_IP", "127.0.0.1" if simulation else "").strip()
    if not ip:
        raise ValueError("Set LEBAI_IP to the LM3 controller address")
    acceleration = float(os.getenv("LEBAI_ACCELERATION", "0.6"))
    velocity = float(os.getenv("LEBAI_VELOCITY", "0.3"))
    if not all(math.isfinite(value) and value > 0 for value in (acceleration, velocity)):
        raise ValueError("LEBAI_ACCELERATION and LEBAI_VELOCITY must be finite and positive")

    node = Node()
    lebai_sdk.init()
    arm = lebai_sdk.connect(ip, simulation)
    if not arm.is_connected():
        raise ConnectionError(f"Could not connect to the Lebai controller at {ip}")
    arm.start_sys()
    try:
        run(node, arm, acceleration, velocity)
    finally:
        arm.stop_sys()
        print("[LM3] SDK controller stopped", flush=True)


if __name__ == "__main__":
    main()
