# Lebai LM3 inspection demo

The demo visits three inspection viewpoints and returns the six-axis LM3 to its named `home` joint position. All three backends use Dora MoveIt's shared planning scene, inverse kinematics, and collision-aware planner. MuJoCo uses the shared trajectory executor. L-Master and the physical LM3 execute the planned joint waypoints through the Lebai SDK.

## MuJoCo quick start

Use a Python virtual environment and a matching Dora CLI and `dora-rs` Python package. The example was tested with Python 3.11 and Dora 1.1.0. Run these commands from the repository root.

```bash
python -m pip install -e dora_moveit -e dora-mujoco -e examples/lebai_lm3
MUJOCO_HEADLESS=1 dora run --stop-after 30s examples/lebai_lm3/dataflows/lm3_mujoco.yml
```

Omit `MUJOCO_HEADLESS=1` to open the MuJoCo viewer. The demo logs each completed viewpoint and the return to `home`.

## L-Master and the physical LM3

```bash
python -m pip install -e dora_moveit -e 'examples/lebai_lm3[sdk]'
```

Start [Lebai's L-Master Docker simulator](https://help.lebai.ltd/en/dev/docker.html) before running the L-Master flow. It defaults to `127.0.0.1`. Set `LEBAI_IP` when the simulator runs on another host.

```bash
dora run examples/lebai_lm3/dataflows/lm3_lmaster.yml
```

For the physical arm, set `LEBAI_IP` to its controller address before launching the hardware flow. This flow starts the controller and runs the inspection sequence automatically.

```bash
LEBAI_IP=192.168.1.100 dora run examples/lebai_lm3/dataflows/lm3_real.yml
```

Both SDK flows accept `LEBAI_ACCELERATION` (default `0.6` rad/s²) and `LEBAI_VELOCITY` (default `0.3` rad/s). The SDK extra uses the Lebai 0.2 API, whose connection accepts a flag selecting simulation or hardware. The SDK node stops the controller when inspection ends. Press Ctrl+C to stop the overall dataflow or interrupt a run.

## Camera capture

Install the `camera` extra with `python -m pip install -e 'examples/lebai_lm3[camera]'` and set `CAPTURE_CAMERA_INDEX` to your camera index. Set `CAPTURE_OUTPUT_DIR` to an absolute directory to choose where the PNGs are saved. By default Dora writes them to `result_captures` relative to the dataflow's working directory. The motion sequence runs on its own when `CAPTURE_CAMERA_INDEX` is unset.

## Model and source

The inspection poses, joint transforms, MuJoCo model, and meshes come from the legacy Lebai LM3 integration at `8bc6594`. The meshes are from `lebai_lm3_support`. Its package manifest lists Liu Fang as author and declares BSD as the package license. IK targets are expressed in the `link_6` flange frame. [Source tree](https://api.github.com/repositories/1108957025/git/trees/8bc65949435bb4a2cbad2fa17765b7cc45d485df) · [Package manifest](https://api.github.com/repositories/1108957025/contents/LM3-lebai/lebai_lm3_support/package.xml?ref=8bc65949435bb4a2cbad2fa17765b7cc45d485df)
