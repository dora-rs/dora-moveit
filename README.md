# dora-moveit

A reusable robot motion planning library for the [dora-rs](https://github.com/dora-rs/dora) dataflow framework. Provides MoveIt-style IK solving, collision-aware OMPL planning, trajectory execution, and a high-level MoveGroup API — for any robot arm.

The core contains no arm of its own. An arm comes as a separate package that describes it (see [`docs/ARM_DESCRIPTION.md`](docs/ARM_DESCRIPTION.md)) and talks to the core through the arm controller contract.

## Features

- **MoveGroup API** — High-level interface similar to ROS MoveIt's MoveGroupCommander
- **IK Solver** — `dls`, a damped-least-squares solver that holds the tool orientation and stays near the current joints (the default); `tracik`, `de` and `simple` stay selectable through `IK_SOLVER_TYPE`
- **Motion Planner** — RRT-Connect (OMPL) with geometric collision detection
- **Planning Scene** — Obstacle management and scene state broadcasting
- **Trajectory Executor** — Quintic spline interpolation with smooth execution
- **Robot-agnostic** — Bring your own arm through a description file or a `ROBOT_CONFIG_MODULE` config class

## Install

Python 3.11 or newer is required (dora-rs 1.1).

```bash
pip install -e dora_moveit -e dora-mujoco
```

Without a source checkout, install both packages from git, at the same commit (the two must use the same one):

```bash
pip install "dora-moveit @ git+https://github.com/dora-rs/dora-moveit@<commit>#subdirectory=dora_moveit"
pip install "dora-mujoco @ git+https://github.com/dora-rs/dora-moveit@<commit>#subdirectory=dora-mujoco"
```

The contracts (`versions.yaml`, `port_types.yaml`) and the reference arm package ship inside `dora_moveit`, so the two commands below work from any directory. `DORA_MOVEIT_CONTRACTS` can still point at another contracts directory.

`dora_moveit` pulls `dora-rs` transitively. If the `dora` CLI is missing, install it with `pip install dora-rs` or `cargo install dora-cli`. The `dora-rs` Python package version must match the `dora` CLI version (`dora --version`), or nodes fail with `version mismatch: message format vX is not compatible with vY`. The MuJoCo viewer needs a display server (X11/Wayland); use headless mode otherwise.

## Check the core with the reference arm

The package ships `ref_arm`, a made-up arm, as a test package, addressed as `--package builtin:ref_arm`. This runs the conformance checks on it up to level 2 (end-to-end in MuJoCo):

```bash
dora-moveit-check check --package builtin:ref_arm --arm ref_arm --level 2 --workspace <dir>
```

## Connect an arm

See [`docs/INTEGRATION.md`](docs/INTEGRATION.md) for how to connect an arm: its description, its adapter node, the dataflow and the conformance check.

## Running a dataflow

Start a dataflow from the directory that holds its YAML, with `dora up` then `dora start <dataflow>.yml`. Stop it with `dora stop` in another terminal (or `Ctrl+C`, then `dora stop`). There is no hot reload: after editing a node, stop the dataflow and start it again. If nodes fail with `ModuleNotFoundError`, install all packages into the Python environment dora uses, or set `PYTHONPATH` in each node's `env:` block.

<!-- arm-packages:begin -->
## Arm packages

Arm packages live in [`dorobot-org/dora-moveit-arms`](https://github.com/dorobot-org/dora-moveit-arms): `gen72`, `lebai_lm3`, `so101` and `ur5e`.

The former in-tree examples, the course material and the images are in the git tag `examples-final`. An external project that needs an old config module can take it from there.
<!-- arm-packages:end -->

## Repository Structure

```
dora_moveit/           # Library package (pip install -e dora_moveit)
  dora_moveit/
    config.py          # RobotConfig protocol + load_config()
    ik_solver/         # IK solver operators
    motion_planner/    # OMPL planner + planning scene
    trajectory_execution/  # Trajectory executor
    collision_detection/   # Collision checking
    workflow/          # MoveGroup API + motion commander
dora-mujoco/           # MuJoCo simulation node
contracts/             # README and CHANGELOG of the interface versions (the data files are in dora_moveit/dora_moveit/contracts/)
docs/                  # Integration guide, arm description, contract
tools/
  render/              # forwards to dora-moveit-render and the compare tool
  conformance/         # forwards to dora-moveit-check (L0 static, L1 fake arm, L2 MuJoCo) and the L1 entry
```

## Usage

### MoveGroup API (ROS MoveIt equivalent)

```python
from dora_moveit.workflow.move_group import MoveGroup

group = MoveGroup("arm")
scene = group.get_planning_scene_interface()

# 1. Named pose
group.set_named_target("home")
group.go(wait=True)

# 2. Joint-space goal (six joints here)
group.go([1.57, -0.785, 1.57, -1.57, -1.57, 0.0], wait=True)

# 3. Cartesian pose goal (IK solved internally; the orientation is matched)
group.set_pose_target([0.35, -0.25, 0.20, 0, 0, 0])   # x, y, z, roll, pitch, yaw
group.go(wait=True)
group.set_pose_target([0.35, -0.20, 0.20])   # x, y, z only: with the default dls solver the tool keeps its orientation
group.go(wait=True)

# 4. Cartesian path (straight line in workspace). Waypoints take 3 (position),
#    6 (position and roll/pitch/yaw) or 7 (position and quaternion) values; the orientation is honoured.
waypoints = [[0.35, -0.25, 0.20, 0, 0, 0], [0.35, 0.25, 0.20, 0, 0, 0]]
trajectory, fraction = group.compute_cartesian_path(waypoints, eef_step=0.01)
group.execute(trajectory, wait=True)   # plan() only plans; execute() sends the trajectory

# 4b. Relative move in the base frame (usually x forward, y left, z up; at most 0.10 m per call).
#     shift_pose_target() plans and runs the move itself: it returns True or False, the reason in last_error.
if not group.shift_pose_target(0.0, 0.0, 0.05):
    print("relative move failed:", group.last_error)

# 5. Collision objects
scene.add_box("obstacle", [0.4, 0.0, 0.3], [0.1, 0.1, 0.3])
group.set_named_target("home")
group.go(wait=True)  # planner avoids the box
scene.remove_world_object("obstacle")

group.shutdown()
```

### Robot Config Injection

Library operators are robot-agnostic. Define a config class for your robot:

```python
# my_app/config/my_robot.py
import numpy as np

class MyRobotConfig:
    NUM_JOINTS = 6  # or 7 for 7-DOF arms
    JOINT_LOWER_LIMITS = np.array([...])
    JOINT_UPPER_LIMITS = np.array([...])
    LINK_TRANSFORMS = [...]  # per-joint axis, xyz, rpy
    COLLISION_GEOMETRY = [...]
    HOME_CONFIG = np.array([...])
    SAFE_CONFIG = np.array([...])
    NAMED_POSES = {"home": np.array([...])}
```

Set the env var in your dataflow YAML:

```yaml
- id: planner
  path: ../my_app/nodes/planner.py
  env:
    ROBOT_CONFIG_MODULE: "my_app.config.my_robot"
```

See [`dora_moveit/dora_moveit/config.py`](dora_moveit/dora_moveit/config.py) for the full `RobotConfig` protocol and [`docs/INTEGRATION.md`](docs/INTEGRATION.md) for how an arm package is wired in.

## Tools for robot packages

- [`dora-moveit-render`](docs/RENDER.md) (`tools/render/render.py` forwards to it) renders a dataflow (`.gen.yml` plus a `render.json` record)
  from a package's manifest 1.1: the package's adapter node and app, and the core backbone behind the safety gate.
- [`dora-moveit-check check`](docs/CONFORMANCE.md) checks that an arm package fits the core:
  L0 static checks, L1 the adapter against the arm controller contract on fake hardware, L2 an end-to-end run in
  MuJoCo. It prints one line per check and the level reached, and writes `report.json`.
- `dora-moveit-arm` commands an arm running `builtin:arm_command` ([`docs/ARM_API.md`](docs/ARM_API.md)).
- `arm-exec/2` lets a robot gateway drive `builtin:arm_command` as its only motion source (managed mode, `ARM_EXEC_CONFIG`; [`docs/ARM_EXEC.md`](docs/ARM_EXEC.md)); `dora-moveit-check arm-exec` runs it end to end on an arm's fake adapter.

Both are explained, with commands you can run on the reference package, in
[`docs/INTEGRATION.md`](docs/INTEGRATION.md#render-a-flow-and-check-a-package).

## Adding a New Robot

See [`docs/INTEGRATION.md`](docs/INTEGRATION.md).

## License

Apache License 2.0 (see [LICENSE](LICENSE)). Versions up to and including commit `4490768` were released under
the MIT License.
