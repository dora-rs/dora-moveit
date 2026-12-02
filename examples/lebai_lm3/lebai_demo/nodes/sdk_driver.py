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


def run(node, arm, acceleration, velocity):
    execution_count = 0
    publish_joint_state(node, arm)
    for event in node:
        if event["type"] == "STOP":
            return
        if event["type"] != "INPUT":
            continue
        if event["id"] == "tick":
            publish_joint_state(node, arm)
        elif event["id"] == "trajectory":
            execution_count += 1
            status = {"execution_count": execution_count, "is_executing": False}
            try:
                points = event["value"].to_numpy().reshape(-1, LM3Config.NUM_JOINTS)
                metadata = event.get("metadata", {})
                if (len(points) == 0
                        or metadata.get("num_waypoints", len(points)) != len(points)
                        or metadata.get("num_joints", LM3Config.NUM_JOINTS) != LM3Config.NUM_JOINTS
                        or not all(LM3Config.is_config_valid(point) for point in points)):
                    raise ValueError("Expected a non-empty trajectory of valid six-joint waypoints")

                for point in points:
                    move_id = arm.movej(point.tolist(), acceleration, velocity, t=0, r=0)
                    if not move_id:
                        raise RuntimeError("Lebai controller rejected a joint waypoint")
                    arm.wait_move(move_id)
                    publish_joint_state(node, arm)
            except Exception as exc:
                print(f"[LM3] Trajectory {execution_count} failed: {exc}", flush=True)
                status.update(success=False, error=str(exc))
            else:
                status["success"] = True

            encoded = json.dumps(status).encode("utf-8")
            node.send_output("execution_status", pa.array(list(encoded), type=pa.uint8()))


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


if __name__ == "__main__":
    main()
