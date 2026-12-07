# Arm controller contract

**Interface version: `arm_controller_contract` 1.2** (`dora_moveit/dora_moveit/contracts/versions.yaml`; rules in `contracts/README.md`).

dora-moveit does not know any particular arm. An arm joins a dataflow through an **adapter node** (role
`arm[<name>]`) that keeps to the contract below. The core's trajectory executor and safety gate talk to the
adapter only through these ports. A new arm only has to keep the contract; the planner, the executor and the
gate do not change. Message codec, defaults and field table: `dora_moveit.controller.messages`.

Units: angles rad, angular velocity rad/s, angular acceleration rad/s², time s. Timestamps are the sender's
`time.time()` (wall clock seconds); comparing old and new is done only inside one process, with a monotonic
clock. Joints are addressed by **chain name and joint name**, both taken from the arm description
(`docs/ARM_DESCRIPTION.md`). A message with a missing joint, an extra joint or a name the adapter does not know
is refused as a whole; nothing is matched by position.

An adapter may also drive a gripper through the optional `end_effector` port (1.1, see "End effector" below).
A 1.0 adapter, with no gripper, is still a valid 1.1 adapter. An adapter may stamp its `arm_joint_state` and
`arm_status` with a source stamp (1.2, see "Source stamps (1.2)" below); a 1.0 or 1.1 adapter sends none and stays
valid.

## Version

The adapter's package manifest requires `arm_controller_contract: ">=1.0,<2"`. Minor versions add optional
fields, enum values and optional ports; a major version is needed when a field is removed or renamed, an
optional one becomes required, or a meaning or unit changes.

`arm_status.contract` is the MAJOR.MINOR of the contract the adapter keeps (`CONTRACT_VERSION` in `messages.py`,
`"1.2"` for this document). A consumer accepts any version with the same major and reads no behaviour from the
minor: a `"1.0"`, a `"1.1"` and a `"1.2"` adapter are read alike, and a `"1.1"` adapter without a gripper is valid.
An adapter built on `SetpointAdapterCore` reports the core's `CONTRACT_VERSION`, so it says `"1.2"` from this version
on, with or without a gripper, and it must stamp (L1 `A9.source_stamps` fails it otherwise). An adapter that reports
`"1.1"` or `"1.0"` sends no stamps and stays valid. The other direction does not hold: a 1.0 core refuses an
`arm_status` that carries `end_effector` (an unknown key), so an adapter that reports `end_effector` needs a 1.1
core, and a 1.1 core refuses a stamped message, so an adapter that stamps needs a 1.2 core. A 1.2 core reads 1.0 and
1.1 messages as before, and a message without the stamp group encodes byte for byte as in 1.1 (apart from
`contract`). Adapters and core share one environment, so this holds wherever a package pins core ≥ this release. "1.1
consumers keep working" holds for consumers that ignore unknown keys, not for the core's own nodes.

## Ports

All messages are UTF-8 JSON in a `uint8[]` Arrow array. The adapter works in one of two modes, fixed by the
package: **setpoint** (it receives a stream of joint targets) or **trajectory** (it receives a timed path and
follows it itself).

| Direction | Port | Mode | Content |
|---|---|---|---|
| in | `joint_setpoint` | setpoint | `{"seq": int, "expires_in": s, "chains": {<chain>: {"names": [...], "position": [...]}}}`; `expires_in` in (0, 1.0] s |
| in | `joint_trajectory` | trajectory | `{"id": str, "timing": "exact"\|"controller", "goal_tolerance": rad, "goal_time_tolerance": s, "chains": {<chain>: [joint names]}, "points": [{"t": s, "chains": {<chain>: [rad...]}}]}` |
| in | `stop` | both | `{"id": str}`: decelerate and hold the current position |
| in | `estop` | both | `{"reason": str}`: any content, a malformed message included, is an emergency stop; latched |
| in | `release` | both | `{"id": str}`: clear the estop latch and hold the current position |
| in | `end_effector` | both, optional | `{"id": str, "position": 0..1, "effort": 0..1 \| null}`: move the gripper (see "End effector") |
| out | `arm_joint_state` | both | `{"stamp": s, "chains": {<chain>: {"names": [...], "position": [...], "velocity": [rad/s or null, ...] or null}}}` plus the optional source stamp (1.2), at least 20 Hz. A velocity that is not measured is `null`, never 0 |
| out | `arm_status` | both | see below; sent at once when something changes, otherwise at least every 0.2 s |

`timing: exact` means the adapter follows the point times as given; `controller` means the times are a hint and
the controller may retime within its limits. `goal_tolerance` is the arrival distance in rad,
`goal_time_tolerance` the time allowed after the last point.

`arm_status`:

```json
{"stamp": s, "contract": "1.2", "mode": "setpoint|trajectory", "timing": "exact|controller|null", "enabled": bool,
 "estop": null | {"reason": str, "state": "issued|confirmed"},
 "stop": null | {"id": str, "state": "issued|confirmed|failed", "stamp_mono_ns": int},  // stamp: only when stamped
 "release": null | {"id": str, "state": "done|refused"},
 "execution": null | {"id": str, "state": "accepted|running|succeeded|failed|cancelled|stopped", "reason": str},
 "fault": null | str,
 "end_effector": {"kind": "gripper", "position": 0..1, "target": 0..1 | null, "id": str | null,
                  "state": "idle|moving|reached|blocked|failed", "fault": str | null}}   // optional
 // optional source stamp (1.2), all four or none: "seq": int, "stamp_mono_ns": int, "source_instance": str,
 // "boot_id": str; and optionally "stamp_uncertainty_ns": int
```

- `stop` and `estop` are answered with `issued` at once. When the arm measurably holds still (below) the state
  becomes `confirmed`; if it is not still within `stop_confirm_timeout_s`, a `stop` goes to `failed`. A setpoint or
  trajectory that reaches the adapter while its stop is `issued` is dropped: it is not followed (a trajectory is
  not started), not refused (no `fault`), and it does not end the stop. Messages on different inputs can arrive in
  a different order than they were sent, so such a message may have been sent before the stop (the gate sends no
  new one while the stop is `issued`; Core side). Once the stop is `confirmed` or `failed`, setpoints and
  trajectories are followed again. Known limit: a setpoint or trajectory sent before a stop that arrives only after
  the adapter has answered the stop (for example a stop confirmed at once because the arm was still) is followed.
  Closing that needs a marker on `stop`, which a later contract version may add. A trajectory-mode adapter built on
  `SetpointAdapterCore` must check `stop_pending(now)` before it starts a trajectory, and drop the trajectory while
  it is true.
- `execution` exists only in trajectory mode. `succeeded` is reported only after the measured position is within
  `goal_tolerance` of the last point.
- `fault` is a short word: `setpoint_refused:<reason>`, `link_lost`, `overtemp`, `tracking`, and so on. A fault that
  latches also sets `estop`, with the fault as its `reason`.
- Setpoint mode: when the last setpoint's `expires_in` has passed without a new one, the adapter stops the arm. A
  setpoint is refused as a whole when chain or joint names do not match the description, a value is not a finite
  number, a value is outside the description's limits, or `expires_in` is not in (0, 1.0] s (a longer lifetime
  would defeat the expiry stop; `SETPOINT_EXPIRY_MAX_S` in `messages.py`, enforced by its decoder). A refusal is
  reported as a `fault` and the arm stays where it is.
- `stop` and `estop` may arrive more than once: the gate re-sends them until the adapter reports them in `arm_status`
  (an `estop`, or a `stop` with that id in any state; Core side), so a copy can still arrive before the adapter's
  first report. Treat copies as one. An
  `estop` while latched changes nothing; a `stop` with the id of the stop the adapter is still holding for
  (`issued` or `confirmed`, no command followed since; a command dropped while it was `issued` does not count)
  changes nothing either. A `stop` with an id that ended
  otherwise (`failed`, or followed by a newer command) is a new stop.

**Still** (the arm is "stopped"): every joint's velocity is below `stop_velocity`, or, when the velocity is
unknown, the position moved less than `still_position_eps` within `still_window_s`.

Defaults (an arm may change them; `DEFAULTS` in `messages.py`):

| Name | Value | Meaning |
|---|---|---|
| `setpoint_expiry_s` | 0.1 s | setpoint lifetime (5 cycles of 20 ms) |
| `stop_velocity` | 0.05 rad/s | still: speed bound |
| `still_window_s` | 0.2 s | still: window for the position test |
| `still_position_eps` | 0.002 rad | still: position change bound |
| `stop_confirm_timeout_s` | 2.0 s | time to be still after `stop` or `estop` |
| `arrival_tolerance` | 0.02 rad | trajectory arrival distance |
| `arrival_settle_s` | 0.2 s | time the arm must stay within the tolerance |
| `arrival_timeout_s` | 2.0 s | most the executor waits after the last point |
| `state_min_rate_hz` | 20 Hz | rate of `arm_joint_state` |
| `status_max_interval_s` | 0.2 s | longest gap between `arm_status` messages |
| `upstream_lost_s` | 1.0 s | time to be still after an input source is lost |
| `ee_timeout_s` | 5.0 s | most a gripper command may stay `moving` before the caller gives up (the adapter does not read it) |
| `start_limit_tolerance` | 0.05 rad | how far outside a limit the executor's start reading may be and still be clamped to the limit (an arm resting on its hard stop). For a joint whose start reading is past a limit, planned waypoints past that same limit by at most this much are clamped too (a plan interpolated from that reading); every other joint and limit gets no tolerance. Further out the execution fails with `start_out_of_limits` or `waypoint_out_of_limits` and nothing is sent |

## End effector (1.1, optional)

An adapter that drives a gripper offers the input `end_effector` and the field `end_effector` in `arm_status`.
**Both or neither**: an adapter with the input reports the field, and an adapter without a gripper has neither.
The package manifest declares it with `end_effector: {kind: gripper}` (`package_manifest` 1.2). A 1.0 adapter is
still a valid 1.1 adapter; a status without the field encodes byte for byte as in 1.0, apart from the `contract`
value (see "Version").

Input `end_effector`: `{"id": str, "position": number, "effort": number | null}`, no other keys. `position` is in
[0, 1]: 1 fully open, 0 closed. `effort` is in [0, 1], a fraction of the adapter's maximum grip, or `null` for the
adapter's default. Both are JSON numbers (not booleans) and finite.

`arm_status.end_effector`: `{"kind": "gripper", "position": number, "target": number | null, "id": str | null,
"state": "idle" | "moving" | "reached" | "blocked" | "failed", "fault": str | null}`. `position` is the measured
opening, `target` the commanded one (`null` when none), `id` that of the command. `moving` runs until the gripper
is at the target (`reached`) or stopped short of it and holding (`blocked`, a normal end for a close on an
object). `idle` means no command yet. A change of `state`, `target`, `id` or `fault` is a change (an `arm_status` goes
out at once); a change of the measured `position` alone is not, it may wait for the next periodic `arm_status`.

Adapter rules:

- The latest command wins. A refused command is refused whole: the gripper stops where it is and the status
  shows `state: "failed"`, `target: null`, the command's `id` (when it had a string id) and `fault:
  "end_effector_refused:<reason>"`. Reasons: `format` (not an object of exactly those keys, a wrong type, a
  boolean number, not JSON), `not_finite` (NaN or an infinity), `out_of_range` (`position` or `effort` outside
  [0, 1]), `estop_latched` (the command arrived while the adapter's estop is latched). `EndEffectorRefused` and
  `decode_end_effector` in `messages.py` implement the first three.
- On `stop` and on `estop` the gripper holds where it is and never opens. A command still `moving` ends as
  `state: "failed"` with `fault: "stopped"` (on `stop`) or `fault: "estop"` (on `estop`).
- A command that already ended (`reached`, `blocked`) keeps its state.
- An arm fault alone leaves the gripper holding. A gripper hardware fault latches an estop with that reason.
- The gripper is disabled after the arm is at rest at exit.
- A gripper command never clears a stop or an estop.

## Source stamps (1.2, optional)

An adapter may stamp `arm_joint_state` and `arm_status` so that a consumer can tell when a measurement was made and
that no message of the stream was skipped. A later protocol relies on this to prove arrival and stop.

Fields. Top-level, on both `arm_joint_state` and `arm_status`: `seq` (integer >= 1), `stamp_mono_ns` (integer >= 0),
`source_instance` (string), `boot_id` (string) and optional `stamp_uncertainty_ns` (integer >= 0, absent = 0). On
`arm_status.stop` (when not null): `stamp_mono_ns` (integer >= 0). Integers are JSON integers, not booleans, in
0..18446744073709551615 (`seq` from 1; the decimal-string form belongs to `arm-exec/2` only). `source_instance` and
`boot_id` are 1 to 128 characters of `[A-Za-z0-9_.:-]` (a uuid4 string and a `/proc/sys/kernel/random/boot_id` value
fit).

All or nothing. A message has all four of `seq`, `stamp_mono_ns`, `source_instance`, `boot_id` or none of them.
`stamp_uncertainty_ns` without the four is refused, and so is `stop.stamp_mono_ns` on a status without them. A
stamped status whose `stop` is not null has `stop.stamp_mono_ns`. `release.stamp_mono_ns` does not exist.

Meanings.

- `arm_joint_state.stamp_mono_ns`: `CLOCK_MONOTONIC` ns when the positions were read from the controller, never later
  than the oldest reading in the message (publish or receive time is wrong).
- `arm_status.stamp_mono_ns`: the read time of the newest measurement the status is based on (with a gripper: when
  `end_effector.position` was read).
- `stop.stamp_mono_ns`: `CLOCK_MONOTONIC` ns when the adapter first reported this stop id in this state: at or after
  the change, never before it.
- `seq`: +1 per published message of one port of one `source_instance`, from 1, never reused. Each port
  (`arm_joint_state`, `arm_status`) has its own counter; one `source_instance` per process start.
- `boot_id`: the stamping host's `/proc/sys/kernel/random/boot_id`, stripped (on macOS, which has no such file:
  `sysctl -n kern.bootsessionuuid`). Stamping needs one of the two: without, `SourceStamper` raises `RuntimeError`.

Rules. Within one `source_instance` and port, `seq` rises by exactly 1 and `stamp_mono_ns` never decreases. A lost
message stays visible as a gap (no renumbering). Rates are unchanged: `arm_joint_state` at least 20 Hz;
`arm_status` on change and at least every 0.2 s. The wall-clock `stamp` stays for 1.1 consumers and is never
evidence; nor is any receive time taken by a consumer.

Compatibility. A 1.2 core reads 1.0 and 1.1 messages as before, and a message without the group encodes byte for
byte as in 1.1 (apart from `contract`). The core's decoders are strict (unknown keys refused), so a **1.1 core
refuses a stamped message**, as a 1.0 core refuses `end_effector`. An adapter that stamps needs a 1.2 core; adapters
and core share one environment, so this holds wherever a package pins core ≥ this release. "1.1 consumers keep
working" holds for consumers that ignore unknown keys, not for the core's own nodes.

Codec: `SourceStamp` and the `source` field of `JointState` and `ArmStatus` in `messages.py`; `Ack.stamp_mono_ns` for
the stop.

## Core side

The core's safety gate `arm_gate` sits between the executor and the adapter. Inputs: `setpoint_in`,
`trajectory_in` (from the executor), `stop_request`, `estop_request`, `release_request` (from `MoveGroup`, an
application or an outside source), `arm_status`, `tick`. Outputs: `joint_setpoint`, `joint_trajectory`, `stop`,
`estop`, `release` (to the adapter), `halt` (to the executor), `gate_status`. The gate forwards a request to the
adapter with its id or reason unchanged. While an estop is latched it drops setpoints and trajectories. After
forwarding a `stop` it also holds back setpoints and trajectories until the adapter reports that stop `confirmed`
or `failed`. The hold ends at the latest `stop_confirm_timeout_s` + 0.5 s after forwarding; the adapter's first
report of that stop id (`issued` included) moves this deadline, only later, to `stop_confirm_timeout_s` + 0.5 s
after the report. The adapter's own timer starts when it receives the stop, no later than that report, so the gate
sends no new motion while the adapter holds the stop `issued`. If the adapter never reports the id, the hold ends at
the first deadline (`last_drop` `stop_unanswered`). One already on its way when the stop went out is dropped by the
adapter if it arrives while the stop is `issued`; one that arrives after the adapter answered the stop is followed
(the known limit in `arm_status` above).

- **Gripper commands.** With a gripper the gate also has the input `end_effector_in` (from `MoveGroup` or an
  application) and the output `end_effector` (to the adapter). It decodes each command with the contract's decoder
  and forwards it unchanged, or drops it: `estop_latched` while an estop is latched, `stop_pending` while a
  forwarded stop is not answered yet, `malformed:<reason>` (`format`, `not_finite`, `out_of_range`) for a command
  the adapter would refuse. A drop sends no `halt` and changes neither the latch nor the pending stop; it is counted
  in `dropped`, sets `last_drop` to `end_effector:<reason>` and is reported in the optional `gate_status` field
  `end_effector_dropped: {"id": str | null, "reason": str}`. That field is absent until the first drop and then
  stays, showing the latest drop, until the next one replaces it (match it to a command by `id`).
  `gate_status.adapter.end_effector` relays the adapter's gripper state.

- **Held-back motion is ended, not paused.** When the gate drops a setpoint or trajectory because a stop is pending
  or an estop is latched, it also sends `halt` (`{"reason": "stop_pending"}` or `{"reason": "estop_latched"}`;
  one per dropped message, so every execution whose motion is dropped is ended) to the executor, which ends that
  execution as `stopped`. A motion that reached the executor
  during the hold therefore never resumes mid-path when the hold ends; the application starts a new one.
- **Re-sent until reported.** The gate re-sends a forwarded `estop` every 0.2 s until the adapter's
  `arm_status` shows `estop`, and a forwarded `stop` (same id) every 0.2 s until the adapter's `arm_status.stop`
  carries that id (`issued`, `confirmed` or `failed`), or the stop hold ends. A lost message is repaired this
  way. A copy can still arrive before the adapter's first report, so the adapter should treat copies as one (see
  `arm_status` above); once it reports the id, no more copies are sent. The stop-pending hold above is unchanged:
  it ends at `confirmed` or `failed`, or at its deadline.
- **Trajectory mode: giving up does not stop the controller yet.** When the executor ends a trajectory-mode
  execution as `failed` on its own (`no_feedback`, `not_arrived`, or a running trajectory replaced by a new one
  that the executor then refuses: `start_out_of_limits`, `waypoint_out_of_limits`, `bad_trajectory`), no `stop`
  is sent to the adapter. The controller runs the trajectory it already holds to its end (and gives up after
  `goal_time_tolerance` if it cannot arrive), while `MoveGroup` already reports failure. In setpoint mode the
  stream simply ends and the adapter's expiry stops the arm. Sending a `stop` in these cases is planned before the
  first trajectory-mode package; until then a trajectory-mode application that needs the arm still after a
  failure calls `stop()`.

The trajectory executor takes `trajectory`, `cartesian_trajectory`, `arm_joint_state`, `arm_status`, `halt`,
`tick`, and sends `setpoint_out` or `trajectory_out` and `execution_status`.

Ground truth for the conformance checks: a stand-in or fake hardware writes the arm's actual joint positions as
JSON lines `{"t": s, "chains": {<chain>: [rad...]}}` to the file named by the environment variable
`ARM_TRUTH_LOG`. A package's L1 run uses its own fake hardware to write this log. With a gripper, each line also
carries the gripper's actual opening (0 closed .. 1 open) under `"end_effector"`.

## What the adapter must do

1. **Do not move at start.** After starting, the adapter only listens and reports. It sends no motion until the
   first valid setpoint or trajectory arrives. A restart after a crash starts the same way.
2. **Report the state honestly.** `arm_joint_state` is sent at least 20 Hz, in the description's names, with
   `null` for a velocity that is not measured. `arm_status` is sent on every change and at least every 0.2 s.
3. **Follow what it is told.** Setpoint mode: the arm moves toward the latest valid setpoint. Trajectory mode: it
   follows the trajectory, and reports `succeeded` only after measured arrival within `goal_tolerance`.
4. **Stop when the commands stop.** In setpoint mode, when the latest setpoint is older than its `expires_in`,
   the arm is stopped, with no new command needed.
5. **`stop` is a two-step answer.** `issued` at once, then `confirmed` when the arm is still (`failed` if it is
   not within `stop_confirm_timeout_s`). While the stop is `issued` the adapter drops setpoints and trajectories.
   After `confirmed` the arm holds its position.
6. **`estop` is latched.** Any `estop` message, including an empty one, one that is not JSON, or one with wrong
   fields, stops the arm: `issued` at once, `confirmed` when still. While latched the adapter drops setpoints and
   trajectories. Only `release` clears the latch. A restart, a reconnection or a timeout never clears it.
7. **`release` is explicit.** `release` clears the latch and holds the current position (`done`). A release while
   nothing is latched is answered `done` and changes nothing; one the adapter cannot honour (for example a
   latching fault that is still present) is answered `refused`. The arm does not resume
   an earlier command after release.
8. **Refuse what is outside the description.** A setpoint with unknown or missing names, non-finite values,
   values outside the limits, or an `expires_in` outside (0, 1.0] s is refused as a whole, reported in `fault`, and
   the arm stays where it is.
9. **Stop when the upstream is gone.** When the source of `joint_setpoint`, `joint_trajectory` or `estop` ends (Dora
   InputClosed or NodeFailed), the adapter treats it as `stop` and is still within `upstream_lost_s`.
10. **Report a lost link and latch.** When the link to the hardware (a CAN bus, USB) is lost, the adapter reports
    `fault: link_lost` and latches an estop (so `estop.reason` is `link_lost`).

## Checklist

"Check" is the L1 conformance check id (`dora_moveit/conformance/arm_l1`, scenarios and rules in [CONFORMANCE_L1.md](CONFORMANCE_L1.md));
"limit" is what that check allows, with the defaults above. An item without a check is review and real-arm work
only. Items 19 to 22 apply only to an adapter that declares a gripper; their checks are SKIP otherwise.

| # | Item | Requirement | Limit | Check |
|---|---|---|---|---|
| 1 | Still at start | No motion in the truth log from start until a command | truth moves < `still_position_eps` in 3 s of listening | `A1.boot_still` |
| 2 | State format | `arm_joint_state` follows the format, names match the description, velocity `null` or finite | every message | `A2.state_format` |
| 3 | State rate | At least 20 Hz | 95th percentile interval ≤ 1 / `state_min_rate_hz` + 0.02 s | `A2.state_rate` |
| 4 | Status rate | `arm_status` at least every 0.2 s and on change | every interval ≤ `status_max_interval_s` + 0.1 s | `A2.status_rate` |
| 5 | Honest velocity | Reported velocity matches the truth log; unknown is `null`, not 0 | every sample where the truth moves > 0.2 rad/s: `null`, or same sign and 0.5–2 × the truth | `A2.velocity_honest` |
| 6 | Follow setpoints | Setpoint mode: the arm reaches a valid target | within `arrival_tolerance` 1.0 s after the last setpoint | `A3.follow` |
| 7 | Trajectory arrival | Trajectory mode: `succeeded` only after measured arrival within `goal_tolerance` | at `succeeded`, truth within `goal_tolerance` + 0.002 rad; waited for up to trajectory time + `arrival_timeout_s` | `A3.traj_arrival` |
| 8 | Setpoint expiry | Stops when the setpoint expires | the arm moved toward the target first (≥ 2 × `still_position_eps`, no `setpoint_refused`); < 0.05 rad of travel from `expires_in` + 0.1 s on (the arm still > 0.1 rad from the target then); at rest by `expires_in` + `stop_confirm_timeout_s` | `A4.expiry_stop` |
| 9 | Stop is two steps | `stop`: `issued` at once, then `confirmed` | both within `stop_confirm_timeout_s`; truth speed < `stop_velocity` at `confirmed` | `A5.stop_two_step` |
| 10 | Stop holds | After `confirmed` the arm stays at its position | truth moves < `still_position_eps` in the 1.0 s after `confirmed` | `A5.stop_holds` |
| 11 | Estop is two steps | `estop`: `issued` at once, then `confirmed` | as `A5.stop_two_step` | `A6.estop_two_step` |
| 12 | Estop is latched | While latched, setpoints and trajectories are dropped; restart does not clear it | commands keep coming for 1.0 s after `confirmed` (at least 0.5 s required); truth moves < `still_position_eps` from `confirmed` to the release; `estop` reported throughout | `A6.estop_latched` |
| 13 | Release is explicit | Only `release` clears the latch; the arm holds and does not resume | `done` with `estop` cleared within 1.0 s; truth moves < `still_position_eps` until a new command; that command reached within `arrival_tolerance` 1.0 s after it | `A6.release_explicit` |
| 14 | Bad estop | Empty, non-JSON or wrongly-formed `estop` messages are an emergency stop | as `A5.stop_two_step` (estop sent as `not json`) | `A6.estop_malformed` |
| 15 | Limits refused | Setpoints with bad names, non-finite values, out-of-limit values or an `expires_in` outside (0, 1.0] s are refused, reported, arm stays | refusal reported within 0.5 s; truth never past a limit by more than 0.005 rad beyond its reading at the start (an arm resting on its hard stop; a start reading is excused only up to `start_limit_tolerance`) | `A7.limits_refused` |
| 16 | Upstream lost | The source of setpoints, trajectories or estop ends: still within `upstream_lost_s` | at rest by `upstream_lost_s` + 0.5 s after the source exits (includes Dora's InputClosed delivery) | `A8.upstream_lost` |
| 17 | Link lost | `fault: link_lost` and a latched estop | — | review; real arm |
| 18 | Motor behaviour on link loss | Hold or fall: declared by the package | — | review (see remaining risks) |
| 19 | Gripper opens and closes | Only with a declared gripper: a command ends `reached` (a close may end `blocked`) for its id | answered within `ee_timeout_s`; at `reached`, gripper truth within 0.03 of the target (`reached_tol` 0.02 + 0.01); at `blocked`, moved more than 0.02 toward the target since the command | `E1.open_close` |
| 20 | Gripper holds on estop | Estop while the gripper closes: the command ends `failed` (`estop`), unless it was reported `reached`/`blocked` within `status_max_interval_s` of the estop and before the first status carrying `estop` (`reached` with the truth at the target); the gripper holds where it is and never opens; a command sent while latched is refused (`estop_latched`) | gripper truth never more than 0.02 above its value when the estop was sent; range ≤ 0.02 from `confirmed` + 0.2 s on (truth samples spanning at least 0.5 s); the latched command refused within 0.5 s | `E2.estop_holds` |
| 21 | Bad gripper commands refused | Out of range, non-finite, without an id, not JSON, effort out of range: refused whole, the gripper stays | each command with an id answered with that id, `state: "failed"`, `target: null` and `fault` `end_effector_refused:*` within 0.5 s; gripper truth range ≤ 0.02 | `E3.malformed_refused` |
| 22 | Gripper holds on stop | Stop while the gripper closes: the command ends `failed` (`stopped`), with the same bounded exception as item 20 (before the first status carrying that stop); the gripper holds and never opens | as `E2.estop_holds` | `E4.stop_holds` |
| 23 | Source stamps | Contract 1.2: `arm_joint_state` and `arm_status` carry `seq`, `stamp_mono_ns`, `source_instance`, `boot_id` (and `stop.stamp_mono_ns` for a non-null stop), all or none | `seq` +1 per port, stamps never backwards, one instance for both ports, this host's boot id; each stamp not later than the probe's monotonic receipt and at most 1.0 s older; `stop.stamp_mono_ns` not later than receipt, constant while `(stop.id, stop.state)` is, `confirmed` not before `issued`, and a stop the probe sent not stamped before it sent it; an adapter that reports 1.1 or 1.0 and stamps nothing is SKIP | `A9.source_stamps` |

## Remaining risks

- **A stamp is only as honest as the adapter's read point.** `stamp_mono_ns` is what the adapter says it is. An
  adapter that stamps the publish time instead of the time it read the controller produces well-formed stamps that
  prove nothing. The contract and L1 can check the format, the order and that a stamp is not in the future or
  absurdly old, not where in the driver the clock was read; that stays review work.
- **A motor that loses its link may not stay put.** The contract can require that a lost link is reported and
  latched (item 17); it cannot say what the motor does once the link is gone. Some drives keep holding their last
  command, some time out and disable (the arm then falls under gravity). Each package writes down which one its
  hardware does, and the user decides whether that is acceptable before real-arm tests.
- **A killed adapter node is not a stopped arm.** If the adapter process is killed (SIGKILL, power loss in the
  host), nothing sends a stop to the hardware. Whether the arm then stops depends on the drive's own command
  timeout. A drive without one keeps executing its last command. This is not covered by any L1 check; the package
  lists it with the hardware's behaviour, and the user accepts it before L4.
