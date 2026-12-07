# Arm command interface

**Interface version: `arm_api` 1.0** (`dora_moveit/dora_moveit/contracts/versions.yaml`; rules in `contracts/README.md`). Every reply carries `"v": 1`, the major version: optional commands, fields and values raise only the minor version.

Applications, command-line tools and the people at the robot command one arm through this interface: move it, open
and close its gripper, stop it, read its state. It is served by the `arm_command` app, which drives MoveGroup
without blocking; the app sits in the same dataflow as the planner, the safety gate and the arm's adapter
(`docs/ARM_CONTROLLER_CONTRACT.md`). A client needs no dora: it sends JSON over loopback UDP. The interface has the
same shape as Dora Nav's command interface (two ports, the same envelope, ack then poll).

## Transport

- **Loopback UDP only**, bound to `127.0.0.1`. One datagram of at most 4096 bytes is one UTF-8 JSON request; the
  server sends one JSON reply to the sender's address. A longer datagram is answered `bad_request`.
- **No reply means not delivered.** The client retries or reports the failure; see "Motions" for retrying a motion.
- Replies can be up to 65507 bytes (a `capabilities` reply is a few kilobytes): read with a 65536-byte buffer.
- The sockets are read on the app's `tick` input (every 50 ms), at most 64 datagrams per socket per tick.
- The sockets are opened only once MoveGroup has connected to the arm, so a request sent while the dataflow
  starts gets no reply instead of running seconds later.
- **Two ports:**

| Port | Variable, default | For | Rules |
|---|---|---|---|
| operator port | `ARM_API_OPERATOR_PORT`, 9988 | the people at the robot and their tools | every command, `release` included |
| app port | `ARM_API_APP_PORT`, 9989 | applications | `release` is refused (`not_allowed`): clearing an estop is left to the people at the robot |

`ARM_API_APP_PORT=off` (any case) turns the app port off; the operator port is always on. The app refuses to start
when the two ports are equal or a port is not a number 1..65535.

There is no authentication: any process on the machine can send any command to either port. The split into an
operator port and an app port is a convention for cooperating tools, not access control.

## Requests and replies

Request:

```json
{"cmd": "move_named", "id": "r1", "name": "ready"}
```

- `cmd`: the command (a string). `id`: optional, 1-64 characters of `[A-Za-z0-9_-]`, echoed in the reply; any other
  `id` makes the request `bad_request` (reply `id` `null`), except on `estop`.
- A JSON `null` in an optional field is the same as leaving the field out. Fields a command does not know are
  ignored. A JSON boolean is never a number.

Reply:

```json
{"v": 1, "id": "r1", "cmd": "move_named", "result": "ok", "reason": "", "ok": true, "motion_id": "r1"}
```

- `v`: the major version. `id`: the request's `id` when it was valid, else `null`. `cmd`: the request's `cmd` cut to
  32 characters, or `null`. `ok`: `result == "ok"`. `reason`: why, when the result is not `ok` (for `refused` one of
  the reasons listed below); `""` otherwise. A command adds its own fields (`motion_id`, `status`, ...).
- `ok` means the command was accepted. For a motion it does not mean the motion has finished: read the outcome with
  `motion` or `status`.

| `result` | Meaning |
|---|---|
| `ok` | accepted |
| `bad_request` | not JSON, not an object, no string `cmd`, an unknown `cmd`, a field of the wrong JSON type, a missing required field, both `positions` and `joints`, or a number that is not finite |
| `not_allowed` | the command is not accepted on this port (`release` on the app port) |
| `gate_unknown` | no `gate_status` from the safety gate in the last 2.0 s |
| `estop_active` | the safety gate is latched (estop) |
| `busy` | a motion of the same resource (arm or gripper) is active |
| `refused` | the command cannot be carried out; `reason` says why |
| `not_active` | `stop` named a motion that is not active |
| `not_found` | `motion` named an id that is not in the history |

**Order of checks:** `bad_request`, then `not_allowed`, then `gate_unknown` or `estop_active`, then `busy`, then
`refused` `duplicate_motion_id`, then the other `refused` reasons. Nothing is sent to the arm when a check fails.

## Commands

| `cmd` | Fields | App port | Operator port | Reply fields |
|---|---|---|---|---|
| `capabilities` | - | yes | yes | `capabilities` |
| `status` | - | yes | yes | `status` |
| `motion` | `motion_id` | yes | yes | `motion` (or `not_found`) |
| `move_named` | `name`, `plan_only`?, `motion_id`?, `chain`? | gated | gated | `motion_id` |
| `move_joints` | `positions` or `joints`, `plan_only`?, `motion_id`?, `chain`? | gated | gated | `motion_id` |
| `move_pose` | `position`, `orientation`?, `plan_only`?, `motion_id`?, `chain`? | gated | gated | `motion_id` |
| `move_relative` | `dx`?, `dy`?, `dz`?, `plan_only`?, `motion_id`?, `chain`? | gated | gated | `motion_id` |
| `gripper` | `position`, `effort`?, `motion_id`? | gated | gated | `motion_id` |
| `gripper_open`, `gripper_close` | `effort`?, `motion_id`? | gated | gated | `motion_id` |
| `stop` | `motion_id`? | yes | yes | - |
| `estop` | `reason`? | yes, always | yes, always | - |
| `release` | - | `not_allowed` | yes (refused `external_gate` with an external gate) | - |

The motion verbs start a motion of one resource: the four `move_*` commands move the arm, the three gripper commands
move the gripper.

Fields (`?`: optional):

| Field | Type and range |
|---|---|
| `motion_id` | string, 1-64 characters of `[A-Za-z0-9_-]`; for a motion verb, default the request `id` (see "Motions") |
| `name` | string: a named pose of the commandable chain (`capabilities.chains[].named_poses`) |
| `positions` | list of numbers (rad), one per joint of the commandable chain, in description order |
| `joints` | object `{joint name: rad}` naming every joint of the commandable chain once; instead of `positions` |
| `position` (`move_pose`) | `[x, y, z]`, numbers (m), the tool point in the base frame |
| `orientation` | `[x, y, z, w]`, a quaternion of any non-zero length (it is normalised); without it the IK solver keeps the tool's current orientation (the default solver) or chooses one |
| `dx`, `dy`, `dz` | numbers (m), a straight tool move in the base frame, each default 0; the length of the move at most 0.10 m (`max_relative_step_m`) |
| `plan_only` | boolean, default false: plan and check, never move |
| `chain` | string: the name of the commandable chain (optional; see below) |
| `position` (`gripper`) | number 0..1: 1 open, 0 closed |
| `effort` | number 0..1; without it the adapter's default |
| `reason` (`estop`) | string, cut to 64 characters, each character outside printable ASCII replaced by `?`; anything else (missing, empty, not a string) becomes `"arm_api"` |

**`bad_request` or `refused` `bad_params`.** A field of the wrong JSON type, a missing required field, both
`positions` and `joints`, or a non-finite number is `bad_request`. A finite value out of range is `refused`
`bad_params`: a gripper `position` or `effort` outside [0, 1], a zero quaternion, the wrong number of `positions`,
`joints` with an unknown or a missing joint name, a `chain` that is not in the description.

**Synchronous refusals** (`refused`, answered at once, nothing sent): `unknown_name` (no such named pose),
`limits` (a joint target outside the description's limits), `step_too_long` (a relative move longer than 0.10 m),
`bad_params`, `no_end_effector` (a gripper verb on an arm without a declared gripper, or before the adapter has
reported its gripper), `multi_chain` (another chain of the description), `duplicate_motion_id`. A gripper command
that MoveGroup refuses for another reason before sending it is `refused` with MoveGroup's reason.

**`chain`.** One chain is commandable: MoveGroup's, the chain named `arm`, else the description's first chain.
`capabilities.chains` lists every chain with `commandable` true or false. A motion verb may name the commandable
chain in `chain`; naming another chain of the description is `refused` `multi_chain`, a name that is not in the
description `refused` `bad_params`.

## Gating and busy

- **Gated** (on both ports, because an arm moves within a person's reach): the motion verbs are refused
  `gate_unknown` without a `gate_status` received in the last 2.0 s, and `estop_active` while the gate is latched.
- `release` also needs a `gate_status` received in the last 2.0 s (`gate_unknown` otherwise).
- **Busy:** one arm motion and one gripper motion at a time, across both ports. Another motion of the same
  resource is `busy`; nothing is preempted. Send `stop` first, then the new motion.

## Motions

**Ack, then poll.** A motion verb is answered at once with its `motion_id`; the motion goes on in the background.
Its outcome is read with `motion` (any record still in the history) or in `status` (the latest one of each
resource).

**`motion_id`.** The request's `motion_id`, else its `id`, else a default `m<wall-clock milliseconds mod 10^8>`
with `-2`, `-3`, ... appended while that id is taken, so two requests without an id in one tick never collide.

**Duplicate ids.** A motion verb whose `motion_id` (given, or defaulted from the request `id`) is the id of an
active motion or of any record still in the history is `refused` `duplicate_motion_id`; nothing is sent and the
existing record does not change. A motion verb whose resource is busy gets `busy` first. So a client that sent a
motion and got no reply sends the same request again with the same id:

- `ok`: the first request did not start a motion; this one did.
- `busy` or `refused` `duplicate_motion_id`: the first request may have arrived. Look the id up with `motion`: when
  it is there, that record is the outcome; when it is `not_found`, the busy resource is another motion's.

This holds only for a request the client really sent before: a `duplicate_motion_id` on a first send means the id
clashes with another motion's, so a client makes ids that do not repeat across its own restarts.

Ids are kept in memory only: when `instance_id` changes (the app restarted) the history and its ids are gone.

**Phases.** An arm motion is `planning`, then `executing`, then `done`; a gripper motion is `executing` from the
ack, then `done`.

**The record:**

```json
{"motion_id": "r1", "cmd": "move_named", "resource": "arm", "state": "SUCCEEDED", "phase": "done",
 "plan_only": false, "executed": true, "reason": "", "age_s": 2.1,
 "plan": {"duration_s": 1.7, "points": 3, "max_joint_change_rad": 1.1, "final_joints": [0.0, 0.5, -0.5, 1.0]}}
```

- `state`: `ACTIVE`, then one of `SUCCEEDED`, `ABORTED`, `CANCELED` (final). `reason`: `""` while active and after
  `SUCCEEDED`, else as below. `executed`: whether a trajectory or a gripper command was sent to the arm.
  `age_s`: seconds since the motion was accepted.
- `plan` (arm motions, once a plan exists): `duration_s`, an estimate at the executor's default speed scales
  (velocity 0.5, acceleration 0.5); `points`; `max_joint_change_rad`, the largest change of any joint from the
  plan's first point; `final_joints`.
- `result` (gripper motions that `SUCCEEDED`): `reached`, or `blocked` (stopped short of the target and holding,
  the normal end of a close on an object).

| `state` | `reason` |
|---|---|
| `ABORTED` | `ik_no_solution`, `ik_limits` (the IK solver's reasons), `plan_failed`, `execution_failed`, `workspace`, `joint_jump` (a relative move whose next step would turn a joint too far), `timeout`; gripper: `failed`, `refused:<why>` (the gate or the adapter refused the command, for example `refused:estop_latched`) |
| `CANCELED` | `user` (`stop`), `estop` (`estop`, or a latch the gate reported) |

**Plan first, always.** Every arm motion is planned without moving, checked, and only then sent to the executor.
`plan_only: true` stops after the checks: the motion ends `SUCCEEDED` with `executed: false` and its `plan`; the arm
never moves. A plan-only motion passes exactly the checks of a real one.

- `move_relative` is planned inside the request (a straight tool path, orientation held). A path that cannot be
  completed shows as a motion acknowledged `ok` that is already `ABORTED` (`ik_no_solution`, `ik_limits` or
  `joint_jump`). A zero move ends `SUCCEEDED` with `executed: false`.
- **A pose plan must end where it was asked:** the tool point of the plan's last point, by forward kinematics,
  within 1 cm of the requested `position`, else the motion ends `ABORTED` `plan_failed` before anything moves.
- **Workspace box** (optional): `ARM_COMMAND_WORKSPACE` = `xmin,ymin,zmin,xmax,ymax,zmax` (m, base frame). The tool
  point must stay inside the box at every point of the plan and between them (checked at joint-space subdivisions
  at most 1 cm of tool travel apart, at most 100 per segment), else the motion ends `ABORTED` `workspace` before
  anything moves. `capabilities.limits.workspace` shows the box, or `null`.
- **Motion timeout:** a motion still active `ARM_COMMAND_MOTION_TIMEOUT_S` seconds (default 30) after it was
  accepted makes the app send a stop, and every active motion ends `ABORTED` `timeout`.
- **Cancel drops late results.** After `stop`, `estop` or a gate latch, the motion is final: a late IK answer, plan
  or execution result for it never changes it, and a plan that arrives for it is never executed.
- **History:** the last 32 motion records, for `motion`. An active record is never dropped; an older id is
  `not_found` and may be used again.

## Stop, estop and release

- **`stop`** stops the arm (the adapter holds it still) and the gripper (it holds where it is): the active arm
  motion and the active gripper motion both end `CANCELED` `user`. With a `motion_id`, it must name an active motion
  (either one; both are stopped), else the reply is `not_active` and nothing is sent. Without one, a stop is always
  sent, even when nothing is active.
- **After a `stop`,** wait until the motion is `CANCELED` and `status.gate.stop.state` is `confirmed` (the adapter
  has reported the arm still) before sending the next motion. `gate.stop.id` is the id of the stop request the
  app sent; it changes with every stop.
- **When `status.gate.stop.state` is `failed`,** the adapter did not see the arm still within
  `stop_confirm_timeout_s` (2.0 s): the arm may still be moving, for example because someone pushes it. Do not send
  the next motion. Send `stop` again and wait for `confirmed`, or send `estop` when the arm must not move, and have
  someone look at the arm.
- **`estop`** is always accepted, on both ports, and never refused: a malformed `reason` becomes `"arm_api"`, a
  malformed `id` gives a reply with `id` `null`. The gate latches until a `release`; every active motion ends
  `CANCELED` `estop`. A latch the gate reports by itself (an estop at the arm, for example) settles active motions
  the same way once the app sees it. `status.gate.latched` shows the latch.
- `estop` is a software stop through the safety gate and the arm's adapter. It is not the machine's hardware
  emergency stop and does not replace it.
- An `estop` must still be a valid JSON datagram of at most 4096 bytes: anything else is `bad_request` and stops
  nothing. The reference client cuts `reason` to 64 characters before sending.
- **`release`** clears the latch. Only the operator port accepts it (`not_allowed` on the app port), and only with a
  `gate_status` received in the last 2.0 s. With an external gate (`ARM_GATE_MODE=external`: the estop belongs to
  the arm's own controller) it is `refused` `external_gate`. Otherwise the release is sent and the reply is `ok`,
  also when the gate is not latched; watch `status.gate.latched` turn false. The arm does not resume an earlier
  motion.
- `status.gate.stop` and `status.gate.estop_state` are the adapter's own report, passed through unchanged from the
  latest `gate_status` (`adapter.stop` `{"id", "state"}` with `state` `issued`, `confirmed` or `failed`, and
  `adapter.estop.state` `issued` or `confirmed`); both are `null` until the adapter has reported one.

## Status

```json
{"robot": "ref_arm", "instance_id": "1e04c6eb-0c34-472c-8352-97554bff09df", "time": 1796000000.25, "stale": [],
 "joints": {"names": ["j1", "j2", "j3", "j4"], "positions": [0.3, -0.4, 0.6, 0.0], "age_s": 0.04},
 "tool_pose": {"position": [-0.04, -0.012, 0.705], "orientation": [-0.015, 0.099, 0.149, 0.984], "frame": "base",
               "age_s": 0.04},
 "gripper": {"kind": "gripper", "position": 1.0, "target": 1.0, "id": "mg-ee-4242-3", "state": "reached", "fault": null,
             "age_s": 0.1},
 "gate": {"latched": false, "latch_reason": null, "age_s": 0.1, "stop": {"id": "mg-stop-4242-2", "state": "confirmed"},
          "estop_state": null},
 "motion": {"motion_id": "r1", "cmd": "move_named", "resource": "arm", "state": "ACTIVE", "phase": "executing",
            "plan_only": false, "executed": true, "reason": "", "age_s": 0.4,
            "plan": {"duration_s": 1.7, "points": 3, "max_joint_change_rad": 1.1, "final_joints": [0.0, 0.5, -0.5, 1.0]}},
 "gripper_motion": null}
```

- `robot`: the description's name. `instance_id`: as in `capabilities`. `time`: the app's wall clock (s).
- `joints`: the commandable chain's joint names and positions (rad). `tool_pose`: the tool point (m) and its
  orientation as a quaternion `[x, y, z, w]` in the base frame, by forward kinematics of those joints.
- `gripper`: the adapter's gripper report (`docs/ARM_CONTROLLER_CONTRACT.md`, "End effector") with `age_s`; `null`
  on an arm without a declared gripper.
- `gate`: the safety gate's `latched` and `latch_reason`, and the adapter's `stop` and `estop_state` (see "Stop,
  estop and release").
- `motion`, `gripper_motion`: the latest record of each resource, active or finished; `null` before the first.
- `age_s`: seconds since the app last received that part (its own receive times). A part older than 2.0 s, or never
  received, is listed in `stale`; a part never received has `null` values. A declared gripper that the adapter has
  never reported is `null` and listed in `stale`.

## Capabilities

`capabilities` is read-only, answered the same way on both ports and independent of the gate. A client reads it
once to learn what this arm offers.

```json
{"api": "arm_api", "version": "1.0", "robot": "ref_arm",
 "instance_id": "1e04c6eb-0c34-472c-8352-97554bff09df",
 "description_sha256": "6b0d282d5508747b52c40754ee154794a3308d0e935fc311d16421ec2a7adab7",
 "resources": ["arm", "gripper"],
 "chains": [{"name": "main", "commandable": true,
             "joints": [{"name": "j1", "lower": -2.8, "upper": 2.8, "velocity": 2.0}, "..."],
             "named_poses": ["home", "ready", "safe"]}],
 "end_effector": {"kind": "gripper"},
 "commands": {"move_named": {"ports": ["app", "operator"],
                             "params": {"name": "string, a named pose, required", "...": "..."}},
              "release": {"ports": ["operator"], "params": {}}, "...": "..."},
 "limits": {"max_relative_step_m": 0.1, "workspace": null, "motion_timeout_s": 30.0},
 "tolerances": {"setpoint_expiry_s": 0.1, "stop_velocity": 0.05, "...": "..."},
 "frames": ["base"], "units": {"position": "m", "angle": "rad"},
 "ports": {"operator": 9988, "app": 9989}}
```

- `resources`: `["arm", "gripper"]` exactly when `end_effector` is not `null`, else `["arm"]`.
- `chains`: every chain of the description; `named_poses` are names (`move_named` takes them).
- `commands`: each command with the ports that accept it and a short text per field. The gripper verbs are listed
  only on an arm with a declared gripper.
- `limits`: `max_relative_step_m`, the workspace box as `{"min": [x, y, z], "max": [x, y, z]}` or `null`, and the
  motion timeout (s).
- `tolerances`: the arm controller contract's defaults (`docs/ARM_CONTROLLER_CONTRACT.md`); the app cannot see an
  adapter's own overrides.
- `ports`: the two ports; `app` is `null` when the app port is off.
- **`instance_id`**: a random UUID (version 4) made once when the app starts, the same in every `capabilities` and
  `status` reply of that run. A client that sees it change knows the app restarted: the motion history and its ids
  are gone.
- **`description_sha256`**: the lowercase hex SHA-256 of the canonical JSON of the description and the configuration
  the app acts on. It is the same across restarts while they stay the same, and changes when any of them changes;
  the ports and `instance_id` are not part of it. The hashed object is

  ```json
  {"description": {"robot": "<description name>",
                   "chains": [{"name": "<chain>", "base_frame": "<the chain's mount parent>",
                               "tool_xyz": [0.0, 0.0, 0.08],
                               "joints": [{"name": "j1", "lower": -2.8, "upper": 2.8, "velocity": 2.0}],
                               "named_poses": {"home": [0.3, -0.4, 0.6, 0.0]}}]},
   "config": {"end_effector": {"kind": "gripper"}, "limits": {"...": "..."}, "tolerances": {"...": "..."}}}
  ```

  with every chain of the description in its order, every joint of a chain, every named pose as the app loads it
  (a description without `safe` gets `safe` equal to `home`), `tool_xyz` `null` for a chain without a tool, every
  number a float, and `config` exactly the `end_effector`, `limits` and `tolerances` of the same `capabilities`
  reply. Canonical JSON: keys sorted, separators `","` and `":"` without spaces, non-ASCII characters kept, UTF-8
  encoded; floats as Python's `json.dumps` writes them (`1.0`, not `1`).

## Time limits

| What | Limit |
|---|---|
| a reply | within 1.0 s of the request (the reference client's timeout; normally within one tick, 50 ms) |
| `stop`: the motion is `CANCELED` (`user`) in `motion` and `status` | 1.0 s |
| `estop`: `status.gate.latched` is true | 1.0 s |
| a part of `status` | listed in `stale` when it is older than 2.0 s |

The first command of each kind after `arm_command` starts can be slower than the rest (the first message on each of
its outputs can take about a second longer), so its reply can miss a 1.0 s timeout. The limits above hold once each
kind has been sent once; the first `estop` after start, in particular, can take longer than 1.0 s to latch the gate.
A client that gets no reply sends the same request again with the same `motion_id`, and when the reply is `busy` or
`refused` `duplicate_motion_id` it reads the outcome with `motion` (see "Duplicate ids" under [Motions](#motions)).

## No deadman

`arm_command` has no deadman and no heartbeat: an accepted motion runs to its end unless something stops it. A
client that wraps callers who can go away, such as a gateway, a bridge or a remote user interface, watches them
and sends `stop` when one disappears. Every motion is bounded: a relative move by `max_relative_step_m` (0.10 m), every motion
by the motion timeout.

## Deployment modes

- **Standalone mode** (`arm_api` 1.0): the two ports serve local tools only: the reference client and its command
  line, user interface tools, and a standalone thin node that speaks another protocol upward and connects to the
  app port. Nothing else connects to them.
- **Managed mode** (opt-in, not part of `arm_api` 1.0): see "Managed mode (arm-exec/2)" below.

## Managed mode (arm-exec/2)

Managed mode makes an SDK gateway the only positive authority over the arm, through a token-authenticated loopback
UDP protocol (arm-exec/2) that `arm_command` serves on its own port. It is on when `ARM_EXEC_CONFIG` names a strict
JSON file, and `arm_api` itself stays 1.0: no reply gets a new field.

The file has exactly these keys, and every one is required (there is no default for any of them; the two TTLs are
the user's safety values):

| Key | Type |
|---|---|
| `protocol` | `"arm-exec/2"` |
| `port` | int, 1..65535 |
| `token` | string, 1..8192 bytes |
| `robot_id` | 1-128 characters of `[A-Za-z0-9_.:-]` |
| `resources` | `["arm","gripper"]` or `["arm"]` |
| `simulated` | bool |
| `max_pending` | int, at least 3 |
| `max_motions` | int, 32..4294967295 (a u32) |
| `health_max_ttl_ns` | u64 as a decimal string, at least 1 |
| `lease_max_ttl_ns` | u64 as a decimal string, at least 1 |

`arm_command` refuses to start (the message names the key, never the token) when the file is malformed or has a
missing, extra or bad key; when `ARM_API_APP_PORT` is not `off`; when `port` equals the operator port; or when
`resources` differs from `capabilities.resources`. The file holds the token: give it mode 0600, owned by the user
that runs `arm_command`. The arm's adapter must run on the same host as `arm_command` (one boot, one monotonic
clock): an adapter on another host stamps another `boot_id`, and the domain never arms (`docs/ARM_EXEC.md`, gateway
note 4).

In managed mode the operator port answers `move_*` and `gripper*` with `not_allowed` (reason "managed by
arm-exec/2"); `status`, `capabilities`, `motion`, `stop`, `estop` and `release` are unchanged, so the people at
the robot keep local recovery. In `capabilities.commands` the motion verbs show `ports: []`. `ARRIVAL_TOLERANCE`
(rad, default 0.02) is the executor's arrival tolerance and is reported as `capabilities.tolerances.arrival_tolerance`.

## Reference client

`dora_moveit.tools.arm_client` is a client for this interface that uses only the Python standard library: one UDP
request per call, one method per command. The file can be copied anywhere and run without dora-moveit installed
(`python arm_client.py ...`).

```python
from dora_moveit.tools.arm_client import ArmClient

arm = ArmClient()                      # the app port: $ARM_API_APP_PORT, else 9989
ack = arm.move_named("home", motion_id="m1")
if ack["ok"]:
    final = arm.wait_motion("m1", timeout=30.0)   # the motion record once it ended, None on timeout
    print(final and final["state"])
arm.stop()                             # holds the arm and the gripper
arm.estop("operator")                  # always accepted
```

`ArmClient(port, host, timeout)` raises `ArmApiError` when no reply arrives within the timeout (not delivered) or
the reply is not JSON; a retry after a lost reply gets `refused` `duplicate_motion_id`, so read the outcome with
`motion` instead. `capabilities()` and `status()` return the payload and raise `ArmApiError` unless the reply is `ok`.
Its default request ids, and so the default motion ids, are `c<6 random hex digits>-<n>`: the prefix is made once
per process, so a restarted client does not reuse the ids of its run before. `wait_motion` skips a poll that gets no
reply and keeps polling until its timeout.

The same client is a command line, `dora-moveit-arm` (or `python -m dora_moveit.tools.arm_client`):

```bash
dora-moveit-arm capabilities
dora-moveit-arm move_named home --wait 30
dora-moveit-arm move_relative 0 0.05 0 --wait 10
dora-moveit-arm stop
dora-moveit-arm --operator release
python -m dora_moveit.tools.arm_client status
```

It prints the reply as one line of JSON. With `--wait S` it prints the acknowledgement (with its `motion_id`) at
once, then, when the wait is over, the reply again with a `final` field: the motion record, or `null` when the motion
did not end in time. Exit codes: 0 `ok`, 1 rejected (any other result), 2 no reply. With `--wait S`, 0 means the
motion ended `SUCCEEDED`, 1 that it ended otherwise, and 2 that there was no reply or it did not end within S
seconds. `--operator` uses `$ARM_API_OPERATOR_PORT`, else 9988, unless `--port` is given.

## Versioning

This document describes `arm_api` 1.0 (`dora_moveit/dora_moveit/contracts/versions.yaml` has the table,
`contracts/CHANGELOG.md` the history). A minor version (1.1, still `"v": 1`) adds a field, a command or an enum value (a result, a reason, a
state); a client ignores fields it does not know. Anything removed or changed in meaning is a new major version
(2.0, replies with `"v": 2`).
