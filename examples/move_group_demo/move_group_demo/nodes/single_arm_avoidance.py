#!/usr/bin/env python3
"""
Single-arm collision-object avoidance demo — course Ch6.5.

Adds a box obstacle to the planning scene, plans around it, then
removes the obstacle.

Usage:
  cd examples/move_group_demo
  dora up
  dora start dataflows/single_arm_avoidance_mujoco.yml

A2_STOP_PROBE=1 (off by default) replaces step 2 with a stop / estop / release probe of the
arm controller contract: 0.5 s into the motion stop(), then estop(), a go() that must be refused,
release() and a go() that must succeed. It prints one "[A2_STOP_PROBE] result" line.
"""
import json
import os
import time

import numpy as np
from dora_moveit.workflow.move_group import MoveGroup

STOP_PROBE = os.environ.get("A2_STOP_PROBE", "0") == "1"


def _json(value):
    return json.loads(bytes(value.to_pylist()).decode("utf-8"))


def stop_probe(group, joint_goal):
    """Stop, estop and release during a real motion; prints what happened.

    Watches execution_status (the executor's state) and dora-mujoco's joint_positions (the simulated
    arm's qpos) next to MoveGroup. Uses two MoveGroup internals: its event pump (_poll_until), to wait
    while events flow, and the last gate_status (_gate_status), to see the estop latch.
    """
    seen = {"exec": {}, "qpos": None}
    handle = group.handle_event

    def watch(event):
        if event.get("type") == "INPUT" and event["id"] == "execution_status":
            seen["exec"] = _json(event["value"])
        elif event.get("type") == "INPUT" and event["id"] == "joint_positions":
            seen["qpos"] = event["value"].to_numpy().copy()
        handle(event)

    group.handle_event = watch
    pump = group._poll_until
    result = {}

    group.go(joint_goal, wait=False)
    pump(lambda: seen["exec"].get("state") == "running", timeout=10.0)
    run_id, t_run, q_run = seen["exec"].get("id"), time.monotonic(), seen["qpos"]
    pump(lambda: False, timeout=0.5)
    result["moving_when_stopped"] = (f'{time.monotonic() - t_run:.2f} s after start, '
                                     f'moved {float(np.max(np.abs(seen["qpos"] - q_run))):.3f} rad')
    result["stop"] = group.stop()
    pump(lambda: seen["exec"].get("id") == run_id and seen["exec"].get("state") != "running", timeout=2.0)
    result["exec_after_stop"] = f'{run_id} {seen["exec"].get("state")} ({seen["exec"].get("reason")})'

    group.estop("a2_stop_probe")
    pump(lambda: (group._gate_status or {}).get("latched") is True, timeout=2.0)
    seen["qpos"] = None
    pump(lambda: seen["qpos"] is not None, timeout=1.0)
    q0 = seen["qpos"]
    result["go_while_estopped"] = group.go(joint_goal, wait=True, timeout=10.0)
    pump(lambda: False, timeout=1.0)
    result["displacement_while_estopped"] = float(np.max(np.abs(seen["qpos"] - q0)))

    result["release"] = group.release()
    result["go_after_release"] = group.go(joint_goal, wait=True)
    group.handle_event = handle
    print(f"[A2_STOP_PROBE] result {result}", flush=True)
    return result["go_after_release"]


def main():
    group = MoveGroup("gen72")
    scene = group.get_planning_scene_interface()

    print("=" * 60)
    print("  GEN72 Single-Arm Avoidance Demo (Course Ch6.5)")
    print("=" * 60)

    # Start at home
    group.set_named_target("home")
    group.go(wait=True)
    time.sleep(1.0)

    # Drop a box in front of the arm
    print("\n[1/4] Adding obstacle_box at [-0.2, -0.15, 0.5] size [0.1, 0.1, 0.5]")
    scene.add_box("obstacle_box", [-0.2, -0.15, 0.5], [0.1, 0.1, 0.5])
    time.sleep(1.0)

    # Move to a joint target on the far side — planner must route around
    print("[2/4] Planning to joint target (planner avoids the box)")
    joint_goal = [1.57, -0.785, 0.0, -1.57, 0.0, 0.785, 0.0]
    if STOP_PROBE:
        success = stop_probe(group, joint_goal)
    else:
        success = group.go(joint_goal, wait=True)
    print(f"    result: {'reached target' if success else 'planning failed'}")
    time.sleep(1.0)

    print("[3/4] Return home (still avoiding the box)")
    group.set_named_target("home")
    group.go(wait=True)
    time.sleep(1.0)

    print("[4/4] Removing obstacle_box")
    scene.remove_world_object("obstacle_box")

    print("\nAvoidance demo complete.")
    group.shutdown()


if __name__ == "__main__":
    main()
