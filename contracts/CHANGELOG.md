# Interface changes

## 2026-12-08 (arm_exec 2.0, unchanged: the settle stop)

- **Settle stop**: a backwards-compatible behaviour change of `arm_command`'s `arm-exec/2`; `arm_exec` stays `2.0`
  in `versions.yaml` (`docs/ARM_EXEC.md`, the `retire` row and gateway note 8). A `retire` of a motion that ended
  after it executed (`SUCCEEDED`, `ABORTED` or `CANCELED`, `executed` true) now sends the retire's fence stop when
  no motion of the stop domain is ACTIVE. The record stays as it is; `evidence` after that fence is positive, so a
  gateway proves the arm still after a success without a revoke, a latch and a rearm. `NO_FENCE_STOP`, which came
  after every success, now comes only for a motion that never executed and for a retire while another motion of
  the domain is ACTIVE.
  - No wire change, so no version change: the schema, the test vectors and their SHA-256, `FenceAck`,
    `StopEnvelope`, `SystemRole`, the stop id `arm-exec:f<seq>:<inst8>`, `describe.protocol` (`arm-exec/2`) and
    the capabilities are unchanged. A gateway written for the earlier behaviour works unchanged and gets the
    positive evidence (it still revokes on `NO_FENCE_STOP`).
  - The `arm-exec` conformance suite has 15 steps (was 14): step 7 now retires step 4's plan-only motion (still
    `NO_FENCE_STOP`), and the new step 7a `arm_exec.settle_after_success` retires step 5's success and asks for
    positive evidence. Packages re-run `dora-moveit-check arm-exec` when they move their core pin.
  - Not in this release: the stop watermark for late setpoints (contract 1.3, F-3).

## 2026-12-06 (arm_exec 2.0)

- **`arm_exec` 2.0** (new): the wire contract of `arm-exec/2` (`docs/ARM_EXEC.md`), the token-authenticated loopback
  UDP protocol a robot gateway uses to drive `arm_command`. Its definition is the schema
  `dora_moveit/contracts/arm_exec_v2.schema.json` plus the test vectors `contracts/test_vectors/arm_exec_v2.json`,
  each with a `.sha256` file (`sha256sum` format). The fingerprint covers the schema's field paths.
  - The schema vocabulary is the one of nav-exec/2 plus three additions, which a validator of the gateway must
    also implement: the scalar type `u32` (a JSON integer 0..4294967295), the spec `{"list": spec, "min": n,
    "max": n}`, and the check `["within", A, B, T]` (the maps A and B have the same keys and every
    `|A[k] - B[k]| <= T`).
  - The gateway copies the schema and the vectors byte-identical and pins their SHA-256; a copy that differs is a
    different contract.
  - Every u64 is a canonical decimal string; `plan.points` and `max_motions` are JSON integers.
  - `dispatch.motion` is the SDK's `Motion` verbatim (`arm_named`, `arm_joints`, `arm_pose`, `arm_relative`,
    `gripper`, each with `plan_only`, `budget_ns` and `valid_until`), and `budget_ns` and `valid_until` are enforced as
    a hard deadline.
  - Every added `REFUSED` and `BACKEND_UNCONFIRMED` detail is an enum in the schema.
- `arm_status/v1` consumers in `port_types.yaml` now include `nodes.arm_command`. A consumer list is not versioned
  (`port_types` stays 2.3).

## 2026-12-06 (contract 1.2, port_types 2.3)

- **`arm_controller_contract` 1.2** (was 1.1). Minor: optional source stamps. An adapter that reports 1.0 or 1.1
  stays valid; an adapter built on `SetpointAdapterCore` reports 1.2 once its core pin includes this release and
  must then stamp (`A9.source_stamps`).
  - New optional top-level fields on `arm_joint_state` and `arm_status`: `seq` (integer >= 1), `stamp_mono_ns`
    (integer >= 0), `source_instance` (string), `boot_id` (string) and optional `stamp_uncertainty_ns` (integer >= 0,
    absent = 0). On a stamped `arm_status`, `stop` (when not null) also carries `stamp_mono_ns` (integer >= 0).
    Integers are JSON integers, not booleans, up to 18446744073709551615. `source_instance` and `boot_id` are 1 to
    128 characters of `[A-Za-z0-9_.:-]`.
  - All or nothing: a message has all four of `seq`, `stamp_mono_ns`, `source_instance`, `boot_id` or none of them.
    `stamp_uncertainty_ns` without the four is refused, and so is `stop.stamp_mono_ns` on a status without them. A
    stamped status whose `stop` is not null has `stop.stamp_mono_ns`. `release` has no stamp.
  - Meanings: `arm_joint_state.stamp_mono_ns` is the `CLOCK_MONOTONIC` time in ns when the positions were read from
    the controller, never later than the oldest reading in the message. `arm_status.stamp_mono_ns` is the read time
    of the newest measurement the status is based on. `stop.stamp_mono_ns` is when the adapter first reported this
    stop id in this state, at or after the change. `seq` rises by 1 per published message of one port of one
    `source_instance`, from 1, never reused; each port has its own counter. `boot_id` is the stamping host's
    `/proc/sys/kernel/random/boot_id`, stripped. Within one `source_instance` and port `stamp_mono_ns` never
    decreases and a lost message stays visible as a gap. The wall-clock `stamp` stays and is never evidence.
  - Compatibility: a 1.2 core reads 1.0 and 1.1 messages as before, and a message without the group encodes byte for
    byte as in 1.1 (apart from `contract`). The core's decoders are strict (unknown keys refused), so a 1.1 core
    refuses a stamped message, as a 1.0 core refuses `end_effector`. An adapter that stamps needs a 1.2 core;
    adapters and core share one environment, so this holds wherever a package pins core ≥ this release. "1.1
    consumers keep working" holds for consumers that ignore unknown keys, not for the core's own nodes.
  - `CONTRACT_VERSION` is `"1.2"`: an adapter built on `SetpointAdapterCore` reports `"1.2"` and must stamp. An
    adapter that reports `"1.1"` or `"1.0"` sends no stamps and stays valid.
- **`port_types` 2.3** (was 2.2). Minor: optional fields on `arm_joint_state` and `arm_status` (the notes of both
  ports): the source stamp above and `arm_status.stop.stamp_mono_ns`. No new ports.

## 2026-12-06 (arm_api 1.0)

- **`arm_api` 1.0** (new): the command interface of the `arm_command` app (`docs/ARM_API.md`): two loopback UDP
  ports (operator and app), one JSON request per datagram and one reply, ack then poll for motions, and a
  read-only `capabilities` query. No other interface changes (`package_manifest` stays 1.2, `port_types` 2.2).

## 2026-12-05 (manifest 1.2, port types 2.2)

- **`package_manifest` 1.2** (was 1.1). Minor: one optional key. `provides.adapters.<name>.end_effector`
  `{kind: gripper}` declares that the adapter has a gripper; refused on a `kind: read` adapter and in a manifest
  older than 1.2. Only an adapter that declares it gets the gripper wiring in a rendered dataflow; every other flow
  renders as before.
- **`port_types` 2.2** (was 2.1). Minor: new optional ports and fields. Ports `end_effector` (gate to arm),
  `end_effector_in` (app to gate) and `end_effector_request` (MoveGroup output, wired to the gate's
  `end_effector_in`); optional fields `arm_status.end_effector`, `gate_status.end_effector_dropped` and
  `gate_status.adapter.end_effector`. A flow whose adapter declares no gripper does not use them.

## 2026-12-05 (contract 1.1)

- **`arm_controller_contract` 1.1** (was 1.0). Minor: an optional input and an optional status field; a 1.0 adapter
  stays valid.
  - New optional input `end_effector` `{id, position, effort}` (`position` and `effort` in [0, 1], `effort` may be
    null) and new optional `arm_status` field `end_effector` `{kind, position, target, id, state, fault}`
    (`kind` `gripper`; `state` `idle`, `moving`, `reached`, `blocked` or `failed`). An adapter has both or neither.
  - A refused gripper command is reported as `fault` `end_effector_refused:<reason>` (`format`, `not_finite`,
    `out_of_range`, `estop_latched`); a `stop` or `estop` ends a moving command as `failed` with `fault`
    `stopped` or `estop`.
  - New default `ee_timeout_s` (5.0 s). Set it for an L1 run with `--set ee_timeout_s=…` (`run.py` and
    `dora-moveit-check`); it is not a manifest tolerance (the executor does not read it, so the renderer refuses it).
  - `arm_status.contract` is the MAJOR.MINOR of the contract the adapter keeps; a consumer accepts any 1.x.
    Adapters built on `SetpointAdapterCore` (and dora-mujoco) now report `"1.1"`, with or without a gripper.
  - A setpoint or trajectory that reaches an adapter while its `stop` is `issued` is dropped: not followed (a
    trajectory is not started), not refused, and the stop goes on to `confirmed` or `failed` as before. It used to
    end the stop as `failed` at once. Messages on different inputs can arrive in a different order than they were
    sent, so such a message may have been sent before the stop. Nothing on the wire changes (`port_types` stays
    2.2). `SetpointAdapterCore` drops it and offers `stop_pending(now)`; the trajectory stand-in and dora-mujoco
    follow.
  - The gate's stop hold lasts while the adapter reports the stop `issued`: the adapter's first report of the stop
    id moves the hold's deadline, only later, to that report + `stop_confirm_timeout_s` + 0.5 s; without a report
    it stays at the time of forwarding + `stop_confirm_timeout_s` + 0.5 s. A trajectory-mode adapter built on
    `SetpointAdapterCore` must check `stop_pending(now)` before it starts a trajectory. Known limit: a command sent
    before a stop that arrives after the adapter answered the stop is followed; closing that needs a marker on
    `stop`, which a later contract version may add.

## 2026-12-05

- **`port_types` 2.1** (was 2.0). Minor: optional fields only; a message without them behaves as before.
  - `plan_request`: optional `request_id` (an int that keeps increasing for the whole life of the dataflow, across
    every producer: the executor keeps one cancel watermark for all of them) and `execute` (default true; false
    plans only). The planners copy both onto `plan_status`, a failure included, and onto the `trajectory`
    metadata (`request_id` only when the request had one); a malformed value gets `plan_status`
    `success: false` without them.
  - `trajectory` and `cartesian_trajectory` metadata: `request_id`, `execute`. The executor ignores
    `execute: false` and never runs a trajectory whose `request_id` is at or below a cancelled one.
  - `stop_request` `{id, cancel_through?}`, `estop_request` `{reason, cancel_through?}`, `halt`
    `{reason, cancel_through?}`: the gate passes an app's `cancel_through` (its newest plan request id) on in the
    `halt`, so a plan still in the planner when the app stops never runs; `"cancel_through": null` is the same as
    absent. The adapter's `stop` `{id}` and `estop` `{reason}` keep their 1.0 fields.
  - `execution_status`: `request_id`, the id of the trajectory last accepted for execution (null without one).
    `MoveGroup` waits for its own request id instead of counting executions, so a cancelled or failed plan does
    not stall the next motion; it still counts when a status has no `request_id` or a null one.
  - `ik_request` (single arm) also takes 3 values `[x, y, z]`: a position-only request; the `dls` solver holds
    the orientation at the seed's, `tracik`, `de` and `simple` leave it free.
- `arm_controller_contract` (1.0), `package_manifest` (1.1) and `arm_description` (1.0) are unchanged.
- Not a versioned interface: the IK node's default solver is now `dls` (`IK_SOLVER_TYPE`; `tracik`, `de` and
  `simple` stay selectable), so render ids change. `MoveGroup.plan()` plans only (`execute: false`);
  `MoveGroup.execute()` sends the trajectory on `cartesian_trajectory`.
- Location only: `versions.yaml` and `port_types.yaml` moved to `dora_moveit/dora_moveit/contracts/` (they ship
  inside the package). No interface version and no file content changed; the `doc:` path of `port_types` in
  `versions.yaml` follows the move.

## 2026-12-03 (A3)

- **`package_manifest` 1.1** (was 1.0). Minor: four optional keys under `provides`, the inputs of the dataflow
  renderer. A 1.0 manifest loads unchanged.
  - `provides.adapters`: adapter nodes (`arm`, `kind` real|fake|sim|read, `mode` setpoint|trajectory, `path` or
    `module`, `args`, `env`, `inputs`, `outputs`, `tolerances`, `model`, `model_build`, `pinned`).
  - `provides.apps`: application nodes (`path` or `module`, `args`, `env`, `uses`, `vars`, `inputs`).
  - `provides.fragments`: name to YAML file.
  - `provides.flows`: named presets (`adapter`, `app`, `fragments`, `set`, `planner`, `backbone`).
  - A manifest 1.2 is rejected with the version message.
- `port_types` (2.0), `arm_description` (1.0) and `arm_controller_contract` (1.0) are unchanged.
- Tools (not versioned interfaces): `tools/render` renders a dataflow from the manifest's adapters, apps, fragments
  and flows (first line of the `.gen.yml`: `# render id: <16 hex digits>`); `tools/conformance/run.py check`
  runs L0 (static), L1 (the fake adapter, A2's checks) and L2 (the sim adapter end to end in MuJoCo) and writes
  `report.json`. See `docs/INTEGRATION.md`, "Render a flow and check a package".

## 2026-12-02 (A2)

The core talks to an arm only through the arm controller contract, behind the safety gate `arm_gate`.

- **`arm_controller_contract` 1.0** (new): `docs/ARM_CONTROLLER_CONTRACT.md`. Adapter node ports, messages, stop /
  estop / release, defaults, the checklist and the L1 checks (`tools/conformance/arm_l1`). The end effector is not
  part of 1.0; an optional `end_effector` port can follow as 1.1.
- **`port_types` 2.0** (was 1.0). Major, because two existing ports change encoding.
  - New ports. Adapter: `arm_joint_state`, `arm_status` (out); `joint_setpoint`, `joint_trajectory`, `stop`,
    `estop`, `release` (in). Executor: `setpoint_out`, `trajectory_out`. Gate: `setpoint_in`, `trajectory_in` (its
    input names for `setpoint_out`, `trajectory_out`), `stop_request`, `estop_request`, `release_request` (in);
    `halt`, `gate_status` (out).
  - Encoding changed: `joint_state` (IK seed, `ik_solver.ik_op`) and `robot_state` (planning scene) go from
    `float32[]` qpos to `uint8[] json` in the `arm_joint_state` format, read by chain and joint name against the
    arm description. They keep their names and are **not** deprecated: the core still reads them, and dataflows
    wire the adapter's `arm_joint_state` to them.
  - Deprecated (new optional key `deprecated` on an entry): `joint_commands`, which the executor no longer produces
    (it sends `setpoint_out` or `trajectory_out`); `joint_positions`, which the core no longer reads (MoveGroup,
    DualMoveGroup and MotionCommander read `arm_joint_state`; the simulator still sends it for example apps that
    read its qpos).
  - A package manifest that requires `port_types: ">=1.0,<2"` is rejected from now on, with a version error.
- Executor environment: `EXEC_INTERP_SPEED` is void (a warning is printed and it is ignored). Trajectories are
  timed from the arm description's velocity and acceleration limits, scaled by `EXEC_VELOCITY_SCALE` and
  `EXEC_ACCEL_SCALE` (default 0.5 each). The core no longer reads `ARM_QPOS_START`, `ARM_QPOS_START_PER_CHAIN`,
  `NUM_ACTUATORS` or `ARM_ACTUATOR_START`.

## 2026-12-02

- `arm_description` 1.0, `package_manifest` 1.0, `port_types` 1.0: first versions.
