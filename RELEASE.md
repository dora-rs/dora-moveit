# Release Notes

## 2026-12-08 — arm_command keeps a gateway's latest retire (arm-exec/2)

`max_pending` now evicts the oldest operation record whatever its kind; the latest revoke, the latest rearm attempt and the record just added are still never evicted. Before, the oldest retire went first and older revokes and rearm attempts were kept. A gateway that settles each executed motion with retire, revoke, a replay of that retire and rearm filled the records with those revokes and attempts (after 8 motions at `max_pending` 16), and from then on each new retire was evicted when its revoke landed: the replay was answered `FENCE_SUPERSEDED` instead of the retire's `FenceAck`. Nothing on the wire changes; `arm_exec` stays 2.0. See "`max_pending`" in `docs/ARM_EXEC.md`.

## 2026-12-06 — A robot gateway drives the arm: arm-exec/2 (`arm_exec` 2.0)

- **The protocol.** `arm-exec/2` (`arm_exec` 2.0, new) is a token-authenticated loopback UDP protocol. A robot gateway uses it to drive `arm_command` as the only positive authority over one stop domain (the arm and its gripper). Its ops are `describe`, `health`, `dispatch` (the SDK's `Motion`, with `budget_ns` and `valid_until` as a hard deadline, under a lease), `lookup`, `renew`, `cancel`, the fences `retire` and `revoke`, stop `evidence`, `rearm` and `state`. A motion that executed and ended `SUCCEEDED` carries `measured`, the stamped joint or gripper sample that confirms the arrival. The definition is the schema `dora_moveit/contracts/arm_exec_v2.schema.json` plus the test vectors `contracts/test_vectors/arm_exec_v2.json`, each pinned by a `.sha256` file; a gateway copies both byte for byte. See `docs/ARM_EXEC.md`.
- **Managed mode.** It is opt-in: `ARM_EXEC_CONFIG` names a strict JSON file. The file needs every one of its ten keys (`protocol`, `port`, `token`, `robot_id`, `resources`, `simulated`, `max_pending`, `max_motions`, `health_max_ttl_ns`, `lease_max_ttl_ns`), and none has a default. The two TTLs are the user's safety values.
  - **Start.** `arm_command` checks the file, then reads the host boot id, before MoveGroup connects. It refuses to start, naming the key and never the token, on a bad file, when `ARM_API_APP_PORT` is not `off`, when `port` equals the operator port, or when `resources` differ from the adapter's. The arm-exec/2 port is bound only after MoveGroup has connected.
  - **Each tick.** At most 32 arm-exec/2 datagrams are answered per 50 ms tick. The arm-exec/2 server's step then runs in place of arm_api's.
  - **Latching.** A new instance starts latched, so nothing moves until the gateway has run revoke, evidence and rearm. A health lapse, an operator `estop` and a latching fault latch the domain and need a new revoke. A lease lapse, a hard deadline and a `cancel` end the motion without latching.
  - **The operator port.** It answers `move_*` and `gripper*` with `not_allowed` ("managed by arm-exec/2"), and lists the motion verbs with `ports: []`. `status`, `capabilities`, `motion`, `stop`, `estop` and `release` work as before, so the people at the robot keep local recovery.
- **`dora-moveit-check arm-exec`.** A new conformance subcommand. It runs `arm_command` in managed mode on an arm's fake adapter and drives it over the wire as a gateway would. Every reply is validated against the packaged schema, with one PASS/FAIL line per step: describe, revoke and evidence, rearm and health, plan only, a measured move, gripper, retire, cancel, lease lapse, budget deadline, past deadline, health lapse, the refused operator motion verbs, and an operator estop. `--health-ttl-ns` and `--lease-ttl-ns` are required and have no default. The values in the docs and tests (1 s and 2 s) are synthetic test values, not a recommendation. Like `arm-api`, it changes no package's level. See `docs/CONFORMANCE.md`.
- **Versions.** `arm_exec` 2.0 is new. `arm_api` stays 1.0: without `ARM_EXEC_CONFIG` the operator and app ports answer as before. Three things change whether or not managed mode is on. The `builtin:arm_command` manifest adds the `arm_status` input (and the `ARM_EXEC_CONFIG` variable). A rendered app's `arm/arm_joint_state` and `arm/arm_status` inputs get `queue_size: 100` (2 s at 50 Hz; dora's default is 10), so a short stall of the app does not drop messages, which the stamps would show as a gap; it is a deeper buffer only, and the rendered text of every app that reads those streams gains a line. They deliberately get no `queue_policy: backpressure`: in dora 1.1 a stalled app would then hold the adapter's `send_output` (up to 60 s), and an app must never stall the arm's control loop. A message dora drops in transport shows as a gap (`SEQ_GAP`, never a positive; see `docs/ARM_EXEC.md`). And `capabilities.tolerances.arrival_tolerance` reports the executor's arrival tolerance (the `ARRIVAL_TOLERANCE` the renderer writes for the app), not the contract default. `arm_controller_contract` stays 1.2 and `port_types` 2.3.

## 2026-12-06 — Source stamps: arm_controller_contract 1.2

- **Contract 1.2.** `arm_joint_state` and `arm_status` carry optional source stamps: `seq`, `stamp_mono_ns` (`CLOCK_MONOTONIC` ns of the read), `source_instance`, `boot_id` and optional `stamp_uncertainty_ns`; a stamped `arm_status.stop` also has `stop.stamp_mono_ns`. A message has all four required fields or none. The reference stand-ins and dora-mujoco stamp their outputs, and level 1 gets the check `A9.source_stamps`, which fails an adapter that reports 1.2 and does not stamp. Port types go to 2.3 (see `contracts/CHANGELOG.md`).
- **For adapter authors.** An adapter that reports contract 1.2 (every adapter built on `SetpointAdapterCore`) must stamp: keep one `SourceStamper` (`dora_moveit.controller.source_stamps`) per process, take the read time at the read itself (right where the positions are copied out of the controller, not at publish time), and call `stamp_state` / `stamp_status` only for a message that is actually sent, so that `seq` rises by exactly 1. A status sent between control cycles uses the newest read time. Both take an optional `uncertainty_ns` (the read's uncertainty, sent as `stamp_uncertainty_ns`). A read time lower than the previous one on that port raises `ValueError`, which ends the adapter: take every read time from one monotonic source. Stamping needs a host boot id (Linux `/proc/sys/kernel/random/boot_id`, macOS `sysctl -n kern.bootsessionuuid`); without one `SourceStamper` raises `RuntimeError`. An adapter that reports 1.1 or 1.0 sends no stamps and stays valid.
- **Compatibility.** A 1.2 core reads 1.0 and 1.1 messages as before, and a message without stamps encodes byte for byte as in 1.1 (apart from `contract`). The core's decoders are strict (unknown keys refused), so a 1.1 core refuses a stamped message; an adapter that stamps needs a 1.2 core.
- **The L1 runner's probe transport.** dora 1.1 can drop a message on its direct zenoh path under load, and `A9.source_stamps` would read that as the adapter's `seq_gap`. `--lossless-probe` (off by default) makes the probe's inputs from the adapter declare `queue_policy: backpressure`, so dora keeps those outputs on its lossless daemon path. A probe that stops draining then holds the adapter's `send_output` (up to 60 s), so it is only for an adapter that is not hardware, and it is refused with `--confirm-each`. `dora-moveit-check` (L1 runs against the `kind: fake` adapter) and the selftest use it. See "The probe's transport" in `docs/CONFORMANCE_L1.md`.

## 2026-12-06 — Commanding an arm from outside the dataflow: arm_api 1.0

- **The interface.** A new neutral command interface, `arm_api` 1.0, lets a program outside the dataflow command one arm over two loopback UDP ports: an operator port (default 9988) and an app port (default 9989). One datagram is one JSON request and gets one JSON reply; no reply means not delivered. A motion command is acknowledged at once with a `motion_id` and its outcome is polled with `status` or `motion` (ack, then poll). `capabilities` reports the robot, an `instance_id` (one per process), the `description_sha256` of the description and configuration, and the `resources` (`arm`, plus `gripper` when the adapter declares one). Motions are plan only, move to a named pose, joint, pose or relative target, and gripper. `stop`, `estop` and `release` are there too, and `status` reports the adapter's measured stop and estop state (`gate.stop`, `gate.estop_state`). A repeated `motion_id` is refused (`duplicate_motion_id`), `stop` and `estop` drop the late results of a cancelled motion, an optional workspace box (`ARM_COMMAND_WORKSPACE`) aborts a plan that leaves it, a motion that does not end is stopped after `ARM_COMMAND_MOTION_TIMEOUT_S` (30 s), and the app port can be turned off with `ARM_API_APP_PORT=off`. The core has no deadman. See `docs/ARM_API.md`.
- **`builtin:arm_command` and the render command.** The new built-in package `builtin:arm_command` adds the `arm_command` app. `dora-moveit-render --package <arm> --package builtin:arm_command --app arm_command --set ARM_API_OPERATOR_PORT=<n> --set ARM_API_APP_PORT=<n>` renders a flow that serves the interface. A `move_group` app learns that its adapter has a gripper through `DORA_MOVEIT_END_EFFECTOR`, written by the renderer only for an adapter that declares one; every gripper-free flow renders exactly as before.
- **Client.** `dora-moveit-arm` and `dora_moveit.tools.arm_client` (standard library only): `ArmClient`, a method per command, `wait_motion`. The command exits 0 when the command is accepted (with `--wait`, when the motion succeeded), 1 when it is rejected or the motion ended otherwise, and 2 when there is no reply.
- **`dora-moveit-check arm-api`.** A new conformance subcommand that runs the interface end to end on an arm's sim adapter and on a fake adapter with the app port off. It exercises each path once, untimed, before its timed checks. It is separate from `check --level 2`, so no package's level changes.
- **`MoveGroup`.** `begin_motion_async(..., execute=False)` plans without moving; new `plan_result()`, `execution_result()` and `gate_status()`; `release(wait=False)`. A stop or an estop also ends a plan-only request that is still in the planner, and late IK answers of a dropped motion are ignored.
- **Versions.** `arm_api` 1.0 is new. `arm_controller_contract` stays 1.1, `package_manifest` 1.2 and `port_types` 2.2; nothing on the wire changes. Flows without a gripper render exactly as before.

## 2026-12-05 — An end effector: a gripper in the arm controller contract 1.1

- **Contract 1.1.** An adapter may have a gripper. New optional input `end_effector` `{id, position, effort}` (`position` and `effort` in [0, 1], 1 is fully open, `effort` may be null for the adapter's default) and a new optional `arm_status.end_effector` `{kind, position, target, id, state, fault}`; an adapter has both or neither. `blocked` (stopped short of the target and holding) is a normal end for a close. The latest command wins and a refused command is refused whole (`end_effector_refused:<reason>`: `format`, `not_finite`, `out_of_range`, `estop_latched`). On `stop` and `estop` the gripper holds where it is and never opens; an arm fault alone leaves it holding; a gripper hardware fault latches an estop; the gripper is disabled after the arm is at rest at exit. New default `ee_timeout_s` (5.0 s).
- **Gate rules.** `arm_gate` has the input `end_effector_in` and the output `end_effector`. It drops a gripper command while latched (`estop_latched`) or while a stop is pending (`stop_pending`), and drops a malformed one; a gripper command never clears a stop or an estop and never sends `halt`. Every drop is reported in `gate_status.end_effector_dropped`.
- **Manifest 1.2.** `provides.adapters.<name>.end_effector: {kind: gripper}` declares the gripper. Only an adapter that declares it gets the gripper wiring in a rendered dataflow; every other flow renders exactly as before. Port types go to 2.2 (see `contracts/CHANGELOG.md`).
- **`MoveGroup`.** `set_gripper(position, effort=None, wait=True, timeout=10.0)` returns `"reached"`, `"blocked"`, `"failed"` or `"refused"` (`"sent"` with `wait=False`); `open_gripper()` and `close_gripper()` are positions 1.0 and 0.0; `gripper_state()` returns the last reported state. A command the gate dropped or the adapter refused sets `last_error`; one that ended `failed` sets it to the adapter's `fault` (`stopped`, `estop`, ...).
- **Reference stand-in and conformance.** The reference adapter `ref_fake` has a fake gripper (`REF_GRIPPER_OBJECT` makes a close stop on an object), built on a reusable `GripperCore`. Level 1 gets four checks for an adapter that declares a gripper, `E1.open_close`, `E2.estop_holds`, `E3.malformed_refused` and `E4.stop_holds`; they are skipped for an adapter that does not.
- **Versions.** `arm_controller_contract` 1.1, `package_manifest` 1.2, `port_types` 2.2. 1.0 adapters and 1.1 manifests keep working unchanged.
- **For adapter authors: the `contract` value.** Adapters built on `SetpointAdapterCore` (and dora-mujoco) now report `contract: "1.1"`. Nothing in the core reads it. A test that pins "1.0" should compare with `CONTRACT_VERSION` or accept any 1.x. A gripperless adapter reporting 1.1 is valid. An adapter that reports `end_effector` needs a 1.1 core: a 1.0 core refuses the unknown key.
- **A stop holds while the adapter reports it `issued`.** An adapter drops a setpoint or trajectory that arrives while its stop is `issued`: it is not followed, not refused, and does not end the stop (before, it ended the stop as `failed` at once). Messages on different inputs can arrive in a different order than they were sent, so such a message may have been sent before the stop. The gate's stop hold lasts while the adapter reports the stop `issued`: the adapter's first report of the stop id moves the hold's deadline, only later, to that report + `stop_confirm_timeout_s` + 0.5 s. A trajectory-mode adapter built on `SetpointAdapterCore` checks `stop_pending(now)` before it starts a trajectory. Nothing on the wire changes. Known limit: a command sent before a stop that arrives after the adapter answered the stop is followed.
- **Fix.** A new motion no longer waits behind a pose motion whose IK request was never answered.

## 2026-12-05 — IK holds the orientation; relative moves; plans can be made without moving and cancelled in flight

- **IK holds the orientation.** The IK node's default solver is now `dls`, a damped-least-squares solver that starts from the current joints and holds the tool orientation (`tracik`, `de` and `simple` stay selectable through `IK_SOLVER_TYPE`). `ik_request` also accepts 3 values (position only).
- **Cartesian paths** use `dls` with a joint-jump guard. `MoveGroup.compute_cartesian_path` accepts 3, 6 or 7 values per waypoint and honours the orientation. New: `MoveGroup.plan_relative_path`, `shift_pose_target(dx, dy, dz)` (base frame, at most 0.10 m per call) and `last_error`.
- **Plan request ids.** Planners copy `request_id` and `execute` into `plan_status` and the `trajectory` metadata. The executor ignores `execute: false`, and a `halt` can carry `cancel_through`, after which the executor never runs an id at or below it. `execution_status` reports the `request_id` of the trajectory last accepted. Port types go to 2.1 (see `contracts/CHANGELOG.md`); every new field is optional.
- **Behaviour change: the orientation of a pose target is now matched.** An app that passed `[x, y, z, 0, 0, 0]` without meaning an orientation should pass `[x, y, z]` (to `set_pose_target`, `ik_request` or as a Cartesian waypoint); with `dls` the tool then keeps its current orientation. `MoveGroup.set_pose_target` now accepts 3 values (position only) besides 6 and 7; `compute_ik` refuses a seed with a 3-value pose (`ValueError`).
- **Behaviour change: `plan()` no longer moves the arm.** It only plans; `execute()` always sends a `cartesian_trajectory`.
- A stop now cancels plans still in flight, and the next motion after a stop or a failed plan no longer stalls. `stop()` and `estop()` end the motion `MoveGroup` waits for at once, as not succeeded (a plan still in the planner included), and a pose motion of `begin_motion_async()` no longer reports success before it runs. A NaN, zero or negative `max_joint_step_rad` or `max_relative_step_m` is refused (`bad_params`) instead of switching its guard off.

## 2026-12-05 — dora run gets exactly one SIGINT when the conformance runner is killed

When the level 1 or level 2 runner was killed with SIGKILL, `dora run` could receive two SIGINTs: the kernel sends the parent-death signal on every reparenting and the runner is multi-threaded. dora-rs 1.1 exits at once on the second one, so an adapter node of a real arm could miss its graceful stop. Both runners now start `dora run` under a small single-threaded guard process that forwards exactly one SIGINT.

## 2026-12-05 — dora-moveit 0.2.0: installable without a source checkout

- **Python 3.11 or newer.** dora-rs 1.1 does not install on older Pythons. Both packages now declare `requires-python >=3.11`.
- **Install from git.** `pip install "dora-moveit @ git+https://github.com/dora-rs/dora-moveit@<commit>#subdirectory=dora_moveit"` (and the same for `dora-mujoco`, at the same commit) gives a working core; no checkout is needed.
- **The contracts ship in the package.** `versions.yaml` and `port_types.yaml` moved to `dora_moveit/dora_moveit/contracts/` (contents unchanged, apart from the path in `port_types`' `doc:`); `DORA_MOVEIT_CONTRACTS` still overrides, and an override directory without `versions.yaml` is an error. The repository's `contracts/` keeps the README and the CHANGELOG.
- **Two commands.** `dora-moveit-render` (the former `tools/render/render.py`, same arguments) and `dora-moveit-check` (the former `tools/conformance/run.py`; only `check`). Module entries: `python -m dora_moveit.render.cli`, `python -m dora_moveit.render.compare_cli`, `python -m dora_moveit.conformance.cli`, `python -m dora_moveit.conformance.arm_l1.run`, `python -m dora_moveit.description.tools.from_config`, `python -m dora_moveit.description.tools.to_mjcf`.
- **`builtin:ref_arm`.** The reference arm package ships in the package (`dora_moveit.conformance.REF_ARM_PACKAGE`) and is addressed as `--package builtin:ref_arm`; an unknown `builtin:` name exits with code 2 and lists the known names. The directory `tools/conformance/ref_arm_package` is gone: use `--package builtin:ref_arm` (or `dora_moveit.conformance.REF_ARM_PACKAGE` from Python); a script that still passes the old path now exits with code 2.
- **Reports gained fields.** `render.json` has `commit_source`; the conformance report has `core_commit_source` and `core_version`. The core identity is the commit of a git checkout, the commit pip recorded for a git install, or else the version. `render.json`'s reproduce command starts with `dora-moveit-render`. For an installed core, `static.core_untouched` watches the installed `dora_moveit` and `dora_mujoco` package files.
- **`tools/` forwards.** The scripts at the old paths stay and forward to the package; relative paths resolve against the caller's directory and exit codes pass through. The selftests run only from a source checkout.
- **CI.** A job builds the wheels, scans them with the same forbidden-word check as the boundary test, installs only the wheels in a clean environment and runs `dora-moveit-render --list` and the level 2 check on `builtin:ref_arm` from outside the repository.

## 2026-12-04 — Arm packages live outside the core

- **The in-tree examples, the course material and the images are removed from the core.** They remain in the git tag `examples-final` and the arm packages are in `dorobot-org/dora-moveit-arms`. A test (`dora_moveit/tests/test_boundary.py`) keeps arm names and vendor SDK dependencies out of the core.
- **`collision_check_op` checks the arm it is given.** It no longer uses a vendor SDK and no longer has a built-in table or ground; the scene holds only the objects sent in `scene_update`. Output changes: `min_distance` is the signed distance from the arm's spheres to the nearest scene object surface (null when there are no scene objects); `penetration_depth` and `contact_point` are removed; point cloud hits are reported in `collision_info` with type `pointcloud`; an invalid request (wrong number of joints, non-finite value) reports `in_collision: true` with an `error`.
- **`dora-mujoco` drops two model defaults.** There is no default `ROBOT_BODY_NAME` (it tries `ROBOT_BODY_NAME`, then a body named like a chassis, then a base) and no forced start pose for a 6-actuator model without a keyframe.

## v0.5.2 — Dora-MoveIt2 PPT Courseware

### New Features
- **PPT courseware generator** (`course-script/generate_ppt.py`): Python-pptx script that generates a 26-slide presentation from the Dora-MoveIt2 course content, with dark theme, comparison tables, code blocks, and architecture diagrams
- **PPT courseware** (`course-script/DoraMoveIt2_课件.pptx`): Ready-to-use 26-slide Chinese courseware covering all 8 chapters of the Dora-MoveIt2 course

## v0.5.1 — Dora-MoveIt2 Course Script

### New Features
- **Dora-MoveIt2 course script** (`course-script/DoraMoveIt2.md`): 8-chapter Chinese course script mirroring the ROS2 MoveIt2 version, adapted for dora-rs + GEN72. Covers environment setup, dataflow basics, robot config, MoveGroup API, single-arm planning, dual-arm coordination, and final demo with complete runnable code examples.

## v0.5.0 — Dual-Arm Coordination & Course Gap Analysis

### New Features
- **`course/` directory**: 8-chapter gap analysis mapping ROS2 MoveIt2 dual-arm manipulation course to dora-moveit2, with development roadmap
- **`DualArmConfig` protocol** (`config.py`): Optional multi-arm fields (`ARM_CHAINS`, `ARM_BASE_TRANSFORMS`, per-chain transforms/limits/poses) with backward-compatible helpers `is_dual_arm()` and `get_arm_config()`
- **Inter-arm collision detection** (`collision_lib.py`): `check_inter_arm_collision()` checks all left×right link pairs
- **14D motion planner** (`planner_ompl_with_collision_op.py`): Dual-arm mode via `{"mode": "dual_arm"}` in plan request, concatenated 14D joint space
- **Dual trajectory executor** (`trajectory_executor.py`): Detects dual-arm config, extracts per-chain joints, outputs 14D commands
- **Dual IK solver** (`ik_op.py`): Accepts JSON `{"left_pose": [6D], "right_pose": [6D]}` requests, solves per-arm, returns combined solution
- **`DualMoveGroup` API** (`workflow/dual_move_group.py`): High-level dual-arm interface with `go()`, `go_left()`, `go_right()`, `set_named_target()`, and scene access
- **Dual GEN72 example** (`examples/dual_gen72/`): Complete example with MuJoCo model (two GEN72 arms on table), config, dataflow, and pick-and-place demo

### Bug Fixes
- Fixed `collision_lib.py` `is_state_valid()` referencing non-existent `result.link1`/`result.link2`/`result.object_name` — corrected to `result.object_a`/`result.object_b`

### Library Changes
- `config.py`: Added `DualArmConfig` protocol, `is_dual_arm()`, `get_arm_config()` (backward compatible)
- `collision_lib.py`: Added `check_inter_arm_collision()` method, fixed attribute bugs
- `planning_scene_op.py`: `RobotState` gains `joint_positions_per_chain`, `update_robot_state()` gains `chain_name` param, dual-arm qpos extraction in `main()`
- `planner_ompl_with_collision_op.py`: Dual-arm mode support with 14D planning, `_setup_dual_robot()`, dynamic metadata
- `trajectory_executor.py`: Dual-arm initialization, per-chain joint extraction, 14D idle home config
- `ik_op.py`: JSON dual-arm request parsing alongside single-arm path

## v0.4.0 — LeKiwi Pick-and-Place Demo

### New Features
- **LeKiwi example** (`examples/lekiwi_pick_place/`): Full MoveGroup API demo for the SO_ARM100 6-DOF arm on LeKiwi omnidirectional mobile base
- **Third-party MJCF model**: Uses SIGRobotics-UIUC/LeKiwi-sim MuJoCo model (Apache 2.0) with modular `<attach>` composition
- **`ARM_ACTUATOR_START` config field**: Trajectory executor pads arm commands into full actuator array, supporting robots with non-arm actuators before arm actuators (e.g., wheel velocity actuators)
- **Top-down pick-and-place**: Ball and plate on pedestals at arm-reachable height; gripper approaches from above, lowers to grasp/place, lifts back up — natural motion path

### Model Details
- 3 omni wheel velocity actuators + 6 arm position actuators (9 total)
- 2 cameras (front + wrist)
- qpos layout: freejoint[0:7], wheels[7:10], arm[10:16]
- Ball on pedestal at [0.30, 0, 0.174], plate on pedestal at [0.30, -0.18, 0.153]

### Library Changes
- `trajectory_executor.py`: Added `_pad_arm_command()` helper and `ARM_ACTUATOR_START`/`NUM_ACTUATORS` config support (backward-compatible)

## v0.3.8 — Ball & Plate Farther from Body, Doubled Ball Size

### Changes
- **Ball far front-left**: Repositioned to [-0.04, 0.25, 0.06] — much farther from body
- **Plate far front-right**: Repositioned to [0.10, 0.25, 0.04] — ~14cm separation from ball
- **Ball doubled in size**: Sphere radius increased from 0.012 to 0.024
- **Updated joint configs**: Pick q=[-0.069, 1.158, -1.553, 1.5, 0, 0], Place q=[0.621, 2.0, -1.868, -0.136, 0, 0]

## v0.3.7 — Nano Pick-and-Place with Joint-Space Goals

### Changes
- **Joint-space pick-and-place**: Rewrote `nano_pick_place_example.py` to use direct joint goals instead of IK pose targets, ensuring reliable reach to ball and plate positions
- **Red ball under gripper**: Repositioned target ball to [-0.025, 0.17, 0.055] directly under the arm's reachable workspace
- **Green place plate**: Added green cylinder at [0.10, 0.09, 0.04] as the placement target
- **FK-scanned joint configs**: Pick config q=[0.13, 0.39, -1.18, 1.5, 0, 0], Place config q=[-1.97, 0.13, -1.45, 0, 0, 0]

## v0.3.6 — Nano Pick-and-Place Demo

### Changes
- **Pick-and-place demo**: Rewrote `nano_pick_place_example.py` as full 10-step sequence (approach, lower, grasp, lift, move, place, release, retreat) using IK-reachable positions
- **Robot body raised**: Added z_offset=0.035 in URDF→MJCF conversion so wheels just touch the ground plane

## v0.3.5 — Nano Full Robot Model (Mobile Base + Arm)

### New Features
- **Full ADORA1 Nano MJCF model** (`nano_full.xml`): Complete 3-wheel omnidirectional mobile base + SO_ARM100 6-DOF arm with all 42 mesh geometries, auto-converted from ground-truth URDF
- **URDF→MJCF conversion script** (`scripts/convert_urdf_to_mjcf.py`): Automated pipeline using MuJoCo's URDF compiler with mesh decimation for oversized STLs and post-processing for actuators/scene setup
- **`ARM_QPOS_START` config field**: Robot configs can now specify where arm joints start in the qpos array, supporting robots with mobile bases (wheels before arm joints)

### Library Changes
- `trajectory_executor.py`: Uses `ARM_QPOS_START` from config for arm joint extraction (backward-compatible with Hunter model)
- `planning_scene_op.py`: Same `ARM_QPOS_START` support for robot state updates
- `move_group.py`: `_extract_arm_joints()` accepts `arm_qpos_start` parameter

### Model Details
- 45 STL meshes (3 omni wheels decimated from 314K→199K faces for MuJoCo's 200K limit)
- 3 passive wheel joints (continuous, no actuators) + 6 arm revolute joints (position actuators)
- qpos layout: wheels[0:3], arm[3:9], target_freejoint[9:16]

## v0.3.0 — Nano Pick-and-Place + Arbitrary Axis Support

### New Features
- **ADORA1 Nano example** (`examples/nano_pick_place/`): Full MoveGroup API demo for the SO_ARM100 6-DOF arm with MuJoCo simulation
- **Generalized rotation axes**: IK solver now supports arbitrary joint rotation axes via Rodrigues' formula (not just pure X/Y/Z), enabling robots with angled joints like the Nano's wrist

### Library Changes
- `advanced_ik_solver.py`: `_rot_axis()` upgraded from pure-axis dispatch to Rodrigues' formula with cardinal fast path
- `ik_op.py`: Same generalization for `NumericalIKSolver.forward_kinematics()`

### Nano Example Contents
- `NanoConfig` with per-joint axis vectors (including angled wrist joints 5 & 6)
- Standalone arm-only MuJoCo XML model with STL meshes
- 5-step MoveGroup demo: named pose, joint goal, Cartesian pose, Cartesian path, collision avoidance
- Dora dataflow YAML with all library operators

## v0.2.0 — UR5e Pick-and-Place + 6-DOF Generalization

### New Features
- UR5e + Robotiq 2F-85 example with pick-and-place demo
- Library generalized for variable DOF (no more hardcoded 7)
- Per-joint rotation axes in LINK_TRANSFORMS
- EE_OFFSET support in FK/IK

## v0.1.0 — Initial Release

- GEN72 7-DOF arm support
- MoveGroup API (5 core ROS MoveIt features)
- OMPL RRT-Connect motion planner with collision detection
- TracIK-inspired multi-strategy IK solver
- MuJoCo simulation integration via dora-rs dataflow
