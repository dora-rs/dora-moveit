"""Core node entry modules: run as ``python -m dora_moveit.nodes.<name>``.

``arm_command`` is an app module (``builtin:arm_command``), not a backbone node, so it is not listed here.
"""

from typing import Dict

NODE_MODULES: Dict[str, str] = {
    "arm_gate": "dora_moveit.nodes.arm_gate",
    "planning_scene": "dora_moveit.nodes.planning_scene",
    "planner": "dora_moveit.nodes.planner",
    "ik_solver": "dora_moveit.nodes.ik_solver",
    "trajectory_executor": "dora_moveit.nodes.trajectory_executor",
}
