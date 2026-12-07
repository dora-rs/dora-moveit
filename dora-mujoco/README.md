# dora-mujoco

A MuJoCo physics simulation node for the Dora dataflow framework. This node provides real-time physics simulation with support for a wide range of robots from the `robot_descriptions` package, as well as custom robot models. Designed for modular robotics control architectures.

## Features

- **Wide Robot Support**: Built-in support for 50+ robot models including quadrupeds, humanoids, arms, drones, and more
- **Flexible Model Loading**: Load robots by name (via robot_descriptions) or direct XML file paths
- **Real-time Simulation**: Continuous physics simulation with configurable tick rates
- **Live Visualization**: Optional MuJoCo viewer for real-time 3D visualization
- **Generic Control Interface**: Accepts control commands for any robot type
- **Rich Data Output**: Joint positions, velocities, accelerations, and sensor data


## Supported Robot Categories

| Category | Examples |
|----------|----------|
| **Quadrupeds** | Unitree Go1/Go2/A1, ANYmal B/C, Boston Dynamics Spot |
| **Humanoids** | Unitree G1/H1, Apptronik Apollo, TALOS, JVRC-1 |
| **Arms** | Franka Panda, KUKA iiwa14, Universal Robots arms |
| **Dual Arms** | Aloha 2, Baxter, YuMi |
| **End Effectors** | Allegro Hand, Shadow Hand, Robotiq 2F-85 |
| **Drones** | Crazyflie 2.0, Skydio X2 |
| **Educational** | Double Pendulum |

## Getting Started

### Install

From a source checkout: `pip install -e dora-mujoco -e dora_moveit`. Without one, install both from git at the same commit (the two must use the same one):

```bash
pip install "dora-moveit @ git+https://github.com/dora-rs/dora-moveit@<commit>#subdirectory=dora_moveit"
pip install "dora-mujoco @ git+https://github.com/dora-rs/dora-moveit@<commit>#subdirectory=dora-mujoco"
```

The conformance check runs this node as the simulator of the reference arm: `dora-moveit-check check --package builtin:ref_arm --arm ref_arm --level 2 --workspace <dir>`.

### Quick Start

1. **Run a simple simulation**:
```bash
dora build demo.yml 
# Start with Unitree Go2 quadruped
dora run demo.yml
```

2. **Use different robots**:
```python
# In main.py, modify the model name (line ~95)
model_path_or_name = "franka_panda"  # Change this line
# Examples: "go2", "franka_panda", "g1", "spot", etc.
```

3. **Use custom robot models**:
```python
# In main.py, use file path instead of model name
model_path_or_name = "/path/to/my_robot/scene.xml"
```

## Usage Examples
TODO

### Available Robot Models
The simulator supports all models from the `robot_descriptions` package. Common names include:

- **Quadrupeds**: `go1`, `go2`, `a1`, `aliengo`, `anymal_b`, `anymal_c`, `spot`
- **Humanoids**: `g1`, `h1`, `apollo`, `talos`, `jvrc`, `cassie`
- **Arms**: `panda`, `ur10e`, `iiwa14`, `gen3`, `sawyer`
- **Hands**: `allegro_hand`, `shadow_hand`, `leap_hand`, `robotiq_2f85`

See [`robot_models.json`](dora_mujoco/robot_models.json) for the complete list.

## Architecture

The `dora-mujoco` node is designed to be **robot-agnostic** and work with **robot-specific controllers**:

```
┌─────────────────┐    
│  Command Node   │    target_pose/cmd_vel
│  (Gamepad, etc) │─────────────┐
└─────────────────┘             │
                                ▼
┌─────────────────┐    control_input   ┌─────────────────┐
│ Robot Controller│───────────────────▶│  dora-mujoco    │
│ (Franka, Husky) │                    │                 │
└─────────────────┘                    │ ┌─────────────┐ │    joint_positions
           ▲                           │ │  Simulator  │ │──────────────────▶
           │        joint_positions    │ │             │ │    joint_velocities  
           └───────────────────────────│ │  ┌────────┐ │ │──────────────────▶
                                       │ │  │Renderer│ │ │    actuator_controls
                                       │ │  └────────┘ │ │──────────────────▶
                                       │ │             │ │    sensor_data
                                       │ └─────────────┘ │──────────────────▶
                                       └─────────────────┘
the control nodes are optional (the robot will still spawn without them)
```

## YAML Specification

### Node Configuration
```yaml
nodes:
  - id: mujoco_sim
    build: pip install -e .
    path: dora-mujoco
    env:
      MODEL_NAME: "go2"  # Robot model name or file path
    inputs:
      TICK: dora/timer/millis/2  # Simulation tick rate (500Hz)
    outputs:
      - joint_positions    # Joint position array
      - joint_velocities   # Joint velocity array  
      - sensor_data       # Sensor readings array
```

### Input Specification
| Input | Type | Description |
|-------|------|-------------|
| `tick` | Timer | Triggers simulation steps and data output |
| `control_input` | `pa.array(float64)` | Control commands for actuators |

**Control Input Format**:
- **Manipulator Arms**: Joint position commands `[q1, q2, ..., q7, gripper]`
- **Mobile Robots**: Wheel velocity commands `[wheel1, wheel2, wheel3, wheel4]`
- **Quadrupeds**: Joint position commands `[hip1, thigh1, calf1, ...]`

### Output Specification
| Output | Type | Description | Metadata |
|--------|------|-------------|----------|
| `joint_positions` | `pa.array(float64)` | Joint positions (qpos) | `timestamp` |
| `joint_velocities` | `pa.array(float64)` | Joint velocities (qvel) | `timestamp` |
| `actuator_controls` | `pa.array(float64)` | Current actuator commands | `timestamp` |
| `sensor_data` | `pa.array(float64)` | Sensor readings (if available) | `timestamp` |

## Arm controller contract (`ROBOT_DESCRIPTION`)

With `ROBOT_DESCRIPTION` set to an arm description file (`docs/ARM_DESCRIPTION.md`), the node is also a
**setpoint-mode adapter** of the arm controller contract 1.2 (`docs/ARM_CONTROLLER_CONTRACT.md`): the arm is
addressed by the description's chain and joint names, and the node keeps the contract's stop, estop and release
rules (`dora_mujoco/arm_adapter.py`, on `dora_moveit.controller.adapter_core.SetpointAdapterCore`). Without
`ROBOT_DESCRIPTION` nothing of this is active and the node behaves as before.

| Direction | Port | Content |
|---|---|---|
| in | `tick` | the control cycle (`dora/timer/millis/10`); the physics advances on `tick` only |
| in | `joint_setpoint`, `stop`, `estop`, `release` | contract messages (UTF-8 JSON in `uint8[]`); no gripper, so no `end_effector` |
| out | `arm_joint_state` | every tick: positions and measured velocities (`qvel`) of the description's joints; source stamps (contract 1.2) with the time the positions were read from the MuJoCo data |
| out | `arm_status` | on every change, else every 0.1 s; source stamps with the newest read time |
| in | `control_input` | **ignored** in this mode (one warning) |
| in/out | `wheel_control`, `joint_positions`, `joint_velocities`, `actuator_controls`, `sensor_data`, NAV_MODE outputs | as before; the outputs are sent on every tick |

| Variable | |
|---|---|
| `ROBOT_DESCRIPTION` | arm description file; turns the contract mode on |
| `ARM_JOINT_MAP` | optional YAML `{<chain>: {<description joint>: <MuJoCo joint>}}` for joints whose MuJoCo name differs; joints not listed are looked up by their own name. A joint missing from the model, or without a position actuator, stops the node with an error that lists the model's joints |
| `SIM_INITIAL_POSE` | optional named pose of the description to start in (sets `qpos` and the actuators' `ctrl`); wins over the model's keyframe and the old 6-joint start pose |
| `ARM_TRUTH_LOG` | optional ground-truth log for the L1 conformance checks (`dora_moveit/conformance/arm_l1`) |

What the simulated arm does in this mode:

- Until the first valid setpoint the arm's actuators hold the start position; the arm does not move.
- The physics runs in real time: each `tick` advances the simulation by the wall time since the previous tick (at
  most 50 ms), because the contract's times are wall time. `PHYSICS_STEPS` is ignored in this mode.
- Setpoints reach the actuators through a drive profile with the description's velocity and acceleration limits
  (a joint without an acceleration reaches full speed in 0.5 s); a smooth stream within the limits is followed
  closely, a step is not passed on as a jump.
- The arm joints' gravity and other bias forces are compensated, as a real arm's servo does.
- The arm joints' damping (10 for every hinge in this node) is lowered to half of force limit / description
  velocity where that is smaller, so that a joint can reach its description velocity.
- `stop`, `estop` and an expired setpoint brake the arm (raised damping, time constant about 5 ms; the position
  servos add no force while braking, their `kv` included) and hold it where it came to rest. A stop or estop is reported `confirmed` once every joint is slower than 0.05 rad/s, both
  measured now and on average over the last tick.

L1 (from the repository root; about 30 s):

```bash
PATH=$PWD/.venv/bin:$PATH MUJOCO_HEADLESS=1 .venv/bin/python -m dora_moveit.conformance.arm_l1.run \
    --adapter dora-mujoco/dora_mujoco/main.py --mode setpoint \
    --description dora_moveit/dora_moveit/conformance/ref_arm_package/arms/ref_arm.arm.yaml \
    --env MODEL_NAME=$PWD/dora_moveit/dora_moveit/conformance/ref_arm_package/sim/ref_arm.xml --work <dir>
```

With the default 10 ms tick no tuning was needed: `A2.state_rate` measured a 95th-percentile interval of about
10.5 ms (limit 70 ms).

## Configuration Options

### Environment Variables
- `MODEL_NAME`: Robot model name or XML file path (default: "go2")

### Custom Robot Models
```python
# Use direct XML file path
env:
  MODEL_NAME: "/path/to/my_robot/scene.xml"
```

### Simulation Parameters
- **Physics Timestep**: Fixed at MuJoCo default (0.002s = 500Hz)
- **Output Rate**: Controlled by `tick` input frequency
- **Control Rate**: Determined by `control_input` frequency

## Development

### Code Quality
```bash
# Format code
uv run ruff check . --fix

# Lint code  
uv run ruff check .

# Run tests
uv pip install pytest
uv run pytest .
```

### Adding New Models
To add support for new robot models:

1. Add the model mapping to [`robot_models.json`](dora_mujoco/robot_models.json):
```json
{
  "category_name": {
    "my_robot": "my_robot_mj_description"
  }
}
```

2. Ensure the model is available in `robot_descriptions` or provide the XML file path directly.

### Creating Robot Controllers

Robot-specific controllers should:
1. Subscribe to `joint_positions` from the simulation
2. Implement robot-specific control logic (IK, dynamics, etc.)
3. Publish `control_input` commands to the simulation



## Troubleshooting

### Common Issues

1. **Model not found**:
   ```
   ERROR: Model file not found for my_robot
   ```
   - Check if the model name exists in `robot_models.json`
   - Verify `robot_descriptions` has the model installed
   - Use absolute file path for custom models

2. **Scene variant missing**:
   ```
   WARNING: Failed to load scene variant
   ```
   - Normal behavior - falls back to robot-only model
   - Scene variants include ground plane and lighting

3. **Control dimension mismatch**:
   ```
   WARNING: Control input size doesn't match actuators
   ```
   - Check that control commands match the robot's actuator count
   - Use `print(model.nu)` to see expected control dimensions

4. **Viewer issues**:
   - Ensure proper OpenGL/graphics drivers
   - Use headless mode for server environments

## Examples

Complete working examples are available in:
- `dora/examples/mujoco-sim/`
  - Target pose control with Cartesian space control
  - Gamepad control with real-time interaction

## License

This project is released under the Apache License 2.0. See the LICENSE file in the repository root for details.

## Contributing

Contributions are welcome! Please:

1. Follow the existing code style (ruff formatting)
2. Add tests for new features
3. Update documentation as needed
4. Submit pull requests with clear descriptions

## Related Projects

- [Dora-rs](https://github.com/dora-rs/dora) - The dataflow framework
- [MuJoCo](https://github.com/google-deepmind/mujoco) - Physics simulation engine  
- [robot_descriptions](https://github.com/robot-descriptions/robot_descriptions) - Robot model collection
