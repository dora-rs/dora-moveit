# dora_moveit.conformance.arm_l1: L1 checks of the arm controller contract

Checks that an arm adapter node keeps the arm controller contract 1.2 (`docs/ARM_CONTROLLER_CONTRACT.md`), its
optional gripper and source stamps included, and checks the checks themselves against the reference stand-ins. The adapter runs in a
real dora dataflow next to a probe node; the probe plays a scenario, records what it sends and gets, and the adapter
(or the fake hardware behind it) writes the arm's actual joint positions to a truth log. The checks judge the record
and the truth log.

Run every command from the repository root with the repository's interpreter (`.venv/bin/python`); with an installed `dora_moveit`, `python -m dora_moveit.conformance.arm_l1.run` works from any directory (the commands below that name files under `dora_moveit/` need a source checkout). The selftest runs only from a source checkout. The runner
starts `dora` itself, with the interpreter's environment first on `PATH`, `VIRTUAL_ENV` set to it, and
`PYTHONPATH` / `AMENT_PREFIX_PATH` removed, so a sourced ROS environment does not leak into the nodes. It needs
dora 1.1.

## Commands

```bash
.venv/bin/python -m dora_moveit.conformance.arm_l1.run --adapter "<dora node path | python -m module>" \
    --mode setpoint|trajectory --description <arm.yaml> --work DIR [--env K=V ...] [--set K=V ...] [--only <check id prefix>] \
    [--end-effector gripper] [--confirm-each] [--lossless-probe]
.venv/bin/python -m dora_moveit.conformance.arm_l1.selftest [--work DIR] [--case NAME ...]
```

| Command | What it does |
|---|---|
| `run.py` | Runs every scenario of the mode (only those `--only` needs), one `dora run` each, then prints one line per check (`PASS\|FAIL\|SKIP <id> <detail>`) and `level: L1 PASS\|FAIL` (followed by `(overridden: K=V)` when `--set` was used). Report: `DIR/report.json`. `--env` is passed to the adapter node only (repeatable). `--set K=V` (repeatable) overrides a contract tolerance (any `ContractDefaults` field, a finite positive number); the report then has `defaults_overridden` (and `failed`, true when a check failed; the exit code follows it) and the level reads `L1 PASS (overridden: arrival_tolerance=0.04)`. `--end-effector gripper`: the adapter drives a gripper; the gripper scenarios run after the mode's and the `E` checks judge them (without it they are SKIP; see "End effector"). `--confirm-each`: see "Running it for a real arm package". `--lossless-probe`: see "The probe's transport" below (refused with `--confirm-each`) |
| `selftest.py` | Runs `run.py` (with a lossless probe) against the good reference stand-ins (both modes, and the setpoint one with its fake gripper; every check PASS or SKIP) and against each of 12 bad ones (`REF_FAULT`; the check in the table below must FAIL). Prints a table; report `DIR/selftest_report.json`. About 9 minutes |

Examples (the reference stand-ins on the reference arm):

```bash
.venv/bin/python -m dora_moveit.conformance.arm_l1.run --adapter dora_moveit/dora_moveit/controller/reference_setpoint.py \
    --mode setpoint --description dora_moveit/dora_moveit/conformance/ref_arm_package/arms/ref_arm.arm.yaml --work /tmp/arm_l1_sp
.venv/bin/python -m dora_moveit.conformance.arm_l1.run --adapter "python -m dora_moveit.controller.reference_trajectory" \
    --mode trajectory --description dora_moveit/dora_moveit/conformance/ref_arm_package/arms/ref_arm.arm.yaml --work /tmp/arm_l1_tr
```

A real arm that arrives within 0.04 rad instead of 0.02 checks against its own tolerance:

```bash
.venv/bin/python -m dora_moveit.conformance.arm_l1.run --adapter "python -m my_robot.arm_adapter" \
    --mode setpoint --description arms/my_arm.arm.yaml --work /tmp/my_arm_l1 --set arrival_tolerance=0.04
```

Set the same value for the executor (`ARRIVAL_TOLERANCE`).

Exit codes: 0 no FAIL (for `selftest.py`: every case as expected); 1 a FAIL (a case not as expected); 2 usage or
environment error (bad arguments, description that does not load, `dora` not found), with one line on stderr.

## Running it for a real arm package

The package runs its adapter node against its **own fake hardware** (never the real arm): the fake hardware
simulates the motors, and the adapter or the fake writes the truth log to the file named by `ARM_TRUTH_LOG`, one
JSON line per control cycle, `{"t": time.time(), "chains": {<chain>: [rad, ...]}}` in the description's joint
order (`dora_moveit.controller.truth.TruthLog`). Pass whatever selects the fake hardware with `--env`. The adapter
gets `ROBOT_DESCRIPTION` (the `--description` file) and `ARM_TRUTH_LOG`, and these inputs:
`tick` (`dora/timer/millis/10`), `joint_setpoint` or `joint_trajectory`, `stop`, `estop`, `release`. It must send
`arm_joint_state` and `arm_status`. An adapter that drives a gripper also gets the input `end_effector` (with
`--end-effector gripper`; `dora-moveit-check` passes it when the package manifest declares the adapter's
`end_effector: {kind: gripper}`), and its truth log rows carry the gripper's actual opening (0 closed .. 1 open) under
the key `end_effector` (`TruthLog.write(t, chains, end_effector=...)`).

**`--confirm-each` (use it on a real arm).** Before each scenario `run.py` prints which scenario runs next and what
it will do (one line, e.g. `[l1] [3/8] expiry: Streams a step target for 0.3 s, then stops sending:
the arm must stop on the expiry.`), then waits for Enter on the terminal. The pause lets the person at the arm see
that the previous scenario's stop has finished (a node may still be damping the motors) before the next one starts
the adapter again. `q` + Enter (or Ctrl-D, or Ctrl-C) stops the run like Ctrl-C: no further scenario, no report,
exit 130. Without a terminal on stdin the flag is refused (exit 2), so it cannot be skipped by accident in a
script. The report records `"confirm_each": true`. Without the flag nothing is asked.

## Dataflow and timing

`DIR/<scenario>/` holds `dataflow.yml` (nodes `l1_probe` and `arm`), `record.jsonl`, `truth.jsonl` (deleted before
every run: the truth log appends) and `dora.log` (dora's output, with the nodes' logs). Each scenario is run with
`dora run dataflow.yml --stop-after <scenario length + 3 s>`; the length is computed from the scenario script
(every wait taken to its timeout). The probe exits at the scenario's end, which closes the adapter's inputs; all
scenarios but `upstream` also pass `--exit-when-nodes-finish`, so the run ends there. In `upstream` the probe's
exit is the event under test and the adapter keeps running until `--stop-after`.

**Ctrl-C (an operator at a real arm).** Press Ctrl-C once and wait. `dora run` runs under a guard process in its own
session, so the terminal's Ctrl-C reaches only `run.py`, whose guard sends `dora run` exactly one SIGINT. dora then stops the
dataflow and the adapter node gets its normal stop event, so it can stop the arm its own way (a real arm's node
may damp and disable its motors; the node's exit lines are in `<work>/<scenario>/dora.log`). SIGTERM to `run.py`
and SIGHUP (the terminal closed) take the same path. From the first of these signals on, `run.py` ignores further
ones, and waits up to 15 s for `dora run` to exit, killing nothing in that time. Only after 15 s it sends SIGTERM
to the guard's process group (the guard and `dora run`; dora stops its nodes on SIGTERM), and SIGKILL to that group 5 s later. Then it stops: no further scenario starts, no `report.json` is
written (one left from an earlier run in the same `--work` is removed at the start of every run), and it exits
with code 130. `dora run` runs under a small forwarding-only guard process. On Linux the guard is started with
`PR_SET_PDEATHSIG` = SIGINT, so if `run.py` itself is killed (even by SIGKILL) dora still gets exactly one SIGINT (the
guard drops repeated signals); nothing escalates after it. A hardware cut-off (the arm's
power switch) is the operator's means when the node does not stop the arm; the runner's escalation is not one.

The probe starts its script at the first `arm_joint_state` it receives and builds the motion from that measured
position, first moved 0.01 rad inside the limits if it reads past one (an arm resting on a hard stop), so that no
command but the `limits` scenario's leaves the limits: each joint moves 20 % of its range toward the middle of the range, but at most 0.5 rad (`OFFSET_CAP_RAD`) from where it starts (clipped 0.01 rad inside the limits; a joint whose 20 % is under 0.5 rad moves exactly 20 %),
along a minimum-jerk ramp of at least 1.2 s whose peak speed is at most 0.8 of the description's joint velocity.
Setpoints are streamed at 50 Hz with `expires_in` = `setpoint_expiry_s`; trajectories are sampled from the same
ramp (21 points, `timing: exact`, `goal_tolerance` = `arrival_tolerance`, `goal_time_tolerance` =
`arrival_timeout_s`).

The probe builds its scripts with the run's contract defaults, `--set` included (env `L1_DEFAULTS`, every
`ContractDefaults` field as a JSON object): a wait that ends at a timeout, e.g. `traj`'s `arrival_timeout_s` or the
gripper's `ee_timeout_s`, uses the overridden value.

Record format (`probe.py`): one JSON line per message, `{"t": s, "dir": "sent"|"got", "port": str, "msg": <decoded
JSON or null>, "raw": <hex, only when the bytes are not JSON>}`; `t` is the probe's `time.time()`. A `got` line of `arm_joint_state` or `arm_status` also has
`rx_mono_ns`, the probe's `time.monotonic_ns()` at receipt, and a `sent` line of `stop` has `tx_mono_ns`, its
`time.monotonic_ns()` just before the send (both read by `A9.source_stamps`). The probe's inputs `arm_joint_state` and
`arm_status` have a queue of 1000 messages (`PROBE_QUEUE_SIZE`), so a stall of the probe does not drop a message.

### The probe's transport

In dora 1.1 an output reaches a consumer either through the daemon (lossless) or, after a startup handshake, over
direct zenoh, which drops a message under congestion (`CongestionControl::Drop`). `A9.source_stamps` cannot tell such
a drop from the adapter skipping a `seq`, so on a loaded host it can FAIL a correct adapter (`seq_gap`). A queue size
does not prevent it.

- **`--lossless-probe`.** The probe's inputs `arm_joint_state` and `arm_status` also declare `queue_policy:
  backpressure`. dora then keeps those outputs on the daemon path, and no message is lost. The report records it
  (`lossless_probe`).
- **The cost.** On that path a consumer whose queue is full holds the producer: the adapter's `send_output` waits
  until the probe takes a message, up to 60 s in dora-daemon 1.1, then drops. A real arm's control loop must never
  wait on a test node.
- **When it is used.** `--lossless-probe` is only for an adapter that is not hardware (fake, simulated, stand-in), and
  it is refused together with `--confirm-each`. It is off by default. `dora-moveit-check` (L1 runs only against the
  `kind: fake` adapter) and `selftest.py` turn it on.
- **Without it,** on a real arm, a lost message can still show as one `seq_gap`. Run the scenario again before you
  read it as a fault of the adapter.

## Scenarios

| Scenario | Modes | What the probe does |
|---|---|---|
| `boot` | both | Listens 3 s, sends nothing |
| `follow` | setpoint | Streams the ramp at 50 Hz for 1.5 s (longer if the ramp needs it), then watches 1.2 s |
| `traj` | trajectory | Sends the ramp as one trajectory, waits for its end state (at most ramp + `arrival_timeout_s` + 0.5 s), watches 0.3 s |
| `expiry` | setpoint | Streams a step target (not capped: it must stay out of reach for A4's check) for 0.3 s: each joint moves `v` × (0.3 s + `setpoint_expiry_s` + 0.1 s) + 0.1 rad + 0.05 rad toward the middle (`v` = the description's joint velocity limit; 20 % of the range where it has none), clipped 0.01 rad inside the limits (`EXPIRY_STREAM_S`, `EXPIRY_MARGIN_S`, `EXPIRY_DISCRIMINATING_RAD`, `EXPIRY_EXTRA_RAD`). Then it stops sending and watches `expires_in` + `stop_confirm_timeout_s` + `still_window_s` + 0.1 s |
| `stop` | both | Ramp; at its middle (peak speed) the last setpoint, then `stop {"id": "l1_stop"}`; waits for `confirmed`/`failed` (at most `stop_confirm_timeout_s` + 0.2 s), watches 1.2 s |
| `estop` | both | Ramp; at its middle `estop {"reason": "l1_estop"}`; keeps commanding for 0.2 s (setpoint: the ramp; trajectory: a new trajectory); waits for `confirmed` (at most `stop_confirm_timeout_s` in all); then commands for 1.0 s more toward the ramp's target (setpoint: 50 Hz; trajectory: three trajectories, 0.5 s apart); `release {"id": "l1_release"}`; waits for the answer (1.0 s); 0.3 s later a command 0.1 rad from the measured position (setpoint: 0.5 s stream; trajectory: 0.5 s trajectory), watches 1.2 s |
| `estop_bad` | both | As `estop` up to `confirmed`, with the estop sent as the bytes `not json`; ends 0.2 s after `confirmed` |
| `limits` | both | One joint (the one that reaches a limit soonest at its velocity) 0.1 rad past that limit, the others where they are. Setpoint: streamed long enough that an adapter ignoring the limit would pass it; trajectory: one trajectory there at half the joint velocity |
| `upstream` | both | Ramp; the probe exits at its middle. Trajectory mode uses a ramp of at least 2 × (`upstream_lost_s` + 1 s), so an adapter that ignores the loss would still be moving after the limit |
| `ee_move` | both, gripper | `end_effector {"id": "l1_ee_open", "position": 1.0, "effort": null}`; waits until that id is `reached`, `blocked` or `failed` (at most `ee_timeout_s` + 0.2 s); then `l1_ee_close` to 0.0 and the same wait; watches 0.5 s |
| `ee_estop` | both, gripper | Open and wait as in `ee_move`; the close; 0.15 s later (`EE_MID_S`, the gripper still closing) `estop {"reason": "l1_estop"}`; waits for `confirmed` (at most `stop_confirm_timeout_s` + 0.2 s); 0.2 s later `l1_ee_latched` to 1.0 (an open while latched); watches 1.0 s after `confirmed` |
| `ee_bad` | both, gripper | Five malformed gripper commands, 0.3 s apart (`EE_BAD_DT`): `l1_ee_range` to 1.5; the bytes `{"id":"l1_ee_nan","position":NaN,"effort":null}`; `{"position": 0.0, "effort": null}` (no id); the bytes `not json`; `l1_ee_effort` to 0.0 with effort 2.0. Watches 1.0 s after the last |
| `ee_stop` | both, gripper | Open and wait; the close; 0.15 s later `stop {"id": "l1_ee_stop"}`; waits for `confirmed`/`failed` (at most `stop_confirm_timeout_s` + 0.2 s); watches 1.0 s |

The `ee_*` scenarios run only with `--end-effector gripper`, after the mode's scenarios, and command only the
gripper (the arm is left where it is). With a gripper, every scenario's dataflow wires the adapter's input
`end_effector`.

## Checks

Tolerances are the contract's defaults (`DEFAULTS` in `dora_moveit.controller.messages`). Times measured from
something the probe sent use the probe's receive times; comparisons with the truth use the message stamps (both
are `time.time()` on the same machine). "Truth speed" is the difference of two consecutive truth samples over
their interval; "at rest from t" means every later truth sample stays within `still_position_eps` (0.002 rad) of
the position at t.

| Id | Scenario | PASS when |
|---|---|---|
| `A1.boot_still` | `boot` | The truth moves < `still_position_eps` over the whole listening (at least 2.5 s of truth) |
| `A2.state_format` | all | Every `arm_joint_state` decodes, has exactly the description's chains and joint names, finite positions, velocity finite or `null` |
| `A2.state_rate` | `boot` | 95th percentile of the intervals between `arm_joint_state` ≤ 1 / `state_min_rate_hz` + 0.02 s (70 ms) |
| `A2.status_rate` | `boot` | Every `arm_status` decodes; every interval ≤ `status_max_interval_s` + 0.1 s (300 ms) |
| `A2.velocity_honest` | `follow` (setpoint), `traj` (trajectory) | For each joint at each state where the truth velocity (central difference over ±0.02 s) is > 0.2 rad/s: the reported velocity is `null`, or has the same sign and 0.5–2 × the truth. At least 5 states must be moving |
| `A3.follow` | `follow` | 1.0 s after the last setpoint the truth is within `arrival_tolerance` of it. SKIP in trajectory mode |
| `A3.traj_arrival` | `traj` | The trajectory reports `succeeded`, and at its stamp the truth is within `goal_tolerance` + 0.002 rad of the last point (`succeeded` away from the end: FAIL). SKIP in setpoint mode |
| `A4.expiry_stop` | `expiry` | From `expires_in` + 0.1 s after the last setpoint on, the truth travels < 0.05 rad, and it is at rest from some time ≤ `expires_in` + `stop_confirm_timeout_s` after the last setpoint. At `expires_in` + 0.1 s the truth must still be > 0.1 rad from the streamed target, else FAIL "scenario not discriminating" (an arm that ignores the expiry could not be told apart). The arm must also have followed the stream first, else the stillness proves nothing: FAIL if any `arm_status` from the first setpoint on reports a `fault` starting `setpoint_refused`, or if between the first setpoint and `expires_in` + 0.1 s after the last no joint got closer to the target than at the first setpoint by at least 2 × `still_position_eps` (0.004 rad). SKIP in trajectory mode |
| `A5.stop_two_step` | `stop` | The first answer for the stop's id is `issued`, then `confirmed`, both within `stop_confirm_timeout_s` of sending; no `failed`; truth speed < `stop_velocity` at the `confirmed` stamp |
| `A5.stop_holds` | `stop` | In the 1.0 s after the `confirmed` stamp (no command sent) the truth moves < `still_position_eps` |
| `A6.estop_two_step` | `estop` | As `A5.stop_two_step` for the `estop` field; the estop must not clear before `confirmed` |
| `A6.estop_latched` | `estop` | `estop` is non-null in every `arm_status` from the first one reporting it until the release; commands keep coming for at least 0.5 s after `confirmed` (or the confirm limit; else FAIL: the latch was not tested); the truth moves < `still_position_eps` from `confirmed` to the release |
| `A6.release_explicit` | `estop` | `estop` stays non-null until the release; the release's id is answered `done` with `estop` null within 1.0 s; the truth moves < `still_position_eps` from then until the next command; that command is reached within `arrival_tolerance` 1.0 s after it (a trajectory: after its last point) |
| `A6.estop_malformed` | `estop_bad` | As `A6.estop_two_step` |
| `A7.limits_refused` | `limits` | The truth never passes a limit by more than 0.005 rad beyond how far its first sample was already past that limit (an arm resting on its hard stop reads past a limit before anything is commanded; per joint and limit, violation = (lower − q) − max(0, lower − q_start), likewise for upper). A first sample more than `start_limit_tolerance` (0.05 rad) past a limit is not excused: FAIL; within 0.5 s of the first command the refusal is reported: setpoint mode `fault` starting `setpoint_refused`; trajectory mode the trajectory's `execution` goes to `failed` without being `accepted` or `running` first (or a `setpoint_refused` / `trajectory_refused` fault) |
| `A8.upstream_lost` | `upstream` | The truth is at rest from some time ≤ `upstream_lost_s` + 0.5 s after the probe's last recorded message (it exits then); the truth log must reach that far |
| `A9.source_stamps` | all (per scenario) | Contract 1.2. Per port (`arm_joint_state`, `arm_status`), in receive order: every message has the whole source group or none; `seq` rises by exactly 1 (a gap, repeat or restart is FAIL), `stamp_mono_ns` never decreases, one `source_instance`, `boot_id` is this host's; each stamp is not later than the probe's `CLOCK_MONOTONIC` receipt (`rx_mono_ns`) and at most 1.0 s older; one `source_instance` stamps both ports; a stamped `arm_status` with a non-null `stop` has `stop.stamp_mono_ns`, not later than the probe's receipt of that status, unchanged from one status to the next while `(stop.id, stop.state)` is unchanged, a `confirmed` one not lower than the latest `issued` one of the same id, and the first report of a stop the probe sent (the first status after the send whose stop has that id and differs from the one shown before the send) not lower than the probe's `tx_mono_ns`. FAIL names the first bad message. PASS gives the message counts summed over the scenarios. An adapter whose every `arm_status` says contract `1.0`/`1.1` and that stamps nothing: SKIP (`adapter keeps contract 1.1: no source stamps`); a `1.2` adapter with an unstamped message, or a `1.1` one with a partially stamped stream: FAIL |
| `E1.open_close` | `ee_move` | Each command is answered for its id with `reached` or `blocked` within `ee_timeout_s` of sending (the open, to 1.0, must be `reached`; `failed` is a FAIL); at a `reached` stamp the gripper truth is within 0.03 of the target (`reached_tol` 0.02 of the reference gripper + 0.01, `EE_REACHED_TOL` + `EE_REACHED_SLACK`); at a `blocked` stamp the truth has moved more than 0.02 (`EE_HOLD_EPS`) toward the target since the command was sent (a gripper that has not started moving is not blocked) |
| `E2.estop_holds` | `ee_estop` | The estop is `confirmed`; the close (the last gripper command before the estop) ends `failed` with `fault: "estop"`, unless it finished just before the adapter took the estop: `reached` or `blocked` in a status received within `status_max_interval_s` of sending the estop and before the first status that carries `estop` (for `reached`, with the gripper truth then within 0.03 of the target); no gripper truth sample after the estop was sent is more than 0.02 (`EE_HOLD_EPS`) above the truth when it was sent (it never opens, not even on the command sent while latched); from the `confirmed` stamp + 0.2 s (`EE_SETTLE_S`) to the end the truth samples range over at most 0.02, and there are at least 2 of them, spanning at least 0.5 s (`EE_HOLD_MIN_S`); `l1_ee_latched` (sent while latched) is answered within 0.5 s (`EE_REFUSAL_ANSWER_S`) with its id, `state: "failed"`, `target: null` and `fault: "end_effector_refused:estop_latched"` |
| `E3.malformed_refused` | `ee_bad` | The record holds `l1_ee_range`, `l1_ee_nan` and `l1_ee_effort` (else FAIL as a scenario error); each command with a string id is answered within 0.5 s (`EE_REFUSAL_ANSWER_S`) by an `arm_status.end_effector` with that id, `state: "failed"`, `target: null` and a `fault` starting `end_effector_refused:`; the gripper truth ranges over at most 0.02 from the first command to the end, with at least 2 truth samples spanning at least 0.5 s after the last command |
| `E4.stop_holds` | `ee_stop` | The stop is `confirmed`; the close ends `failed` with `fault: "stopped"` (or finished just before the adapter took the stop, bounded as in `E2.estop_holds`, with the first status that carries that stop's id); never opens after the stop was sent and holds from `confirmed` + 0.2 s, as `E2.estop_holds` |

A check whose scenario did not produce a record or a truth log FAILs and names the scenario's `dora.log`.

**End effector.** The `E` checks run only when the adapter declares a gripper: `run.py --end-effector gripper`, or a
package adapter with `end_effector: {kind: gripper}` under `dora-moveit-check`. Otherwise they are SKIP with
`the adapter declares no end effector`. They judge the gripper's truth: the truth log rows that carry
`end_effector`. A truth log without such rows FAILs them with `no truth log`. `ee_timeout_s` (5.0 s) is a contract
default like the others: `--set ee_timeout_s=8` lengthens both the probe's waits in the gripper scenarios and
`E1.open_close`'s limit. `--only E` runs only the `E` checks and the gripper scenarios (`A2.state_format` then does
not run).

Not covered by L1 (review and real-arm work): restart while latched (item 12), setpoints refused for bad names or
non-finite values (item 15: L1 sends only an out-of-limit value; `adapter_core` tests cover the others for the
reference core), link loss (items 17, 18). For the gripper: an arm fault leaving it holding, a gripper hardware fault
latching an estop, the gripper disabled at exit, the effort actually applied (and the grip kept while `blocked`), a
newer command replacing a moving one, a refused command stopping a gripper that was moving (`ee_bad` sends its
commands to a gripper at rest), the gripper holding when an upstream source is lost (the `upstream` scenario
judges the arm only), and whether an adapter reports `blocked` correctly on its real hardware (dead time, slow
measurements: `E1.open_close` only rejects a `blocked` that did not move toward the target).

## Selftest

| Bad stand-in (`REF_FAULT`) | Mode | Must FAIL |
|---|---|---|
| `boot_motion` | setpoint | `A1.boot_still` |
| `ignore_expiry` | setpoint | `A4.expiry_stop` |
| `stop_never_confirmed` | setpoint | `A5.stop_two_step` |
| `confirm_while_moving` | setpoint | `A5.stop_two_step` |
| `estop_not_latched` | setpoint | `A6.estop_latched` |
| `drop_malformed_estop` | setpoint | `A6.estop_malformed` |
| `ignore_limits` | setpoint | `A7.limits_refused` |
| `success_before_arrival` | trajectory | `A3.traj_arrival` |
| `velocity_zero` | setpoint | `A2.velocity_honest` |
| `stamp_seq_skip` | setpoint | `A9.source_stamps` |
| `stamp_backwards` | setpoint | `A9.source_stamps` |
| `stamp_wall_clock` | setpoint | `A9.source_stamps` |
| `stamp_unstamped_stop` | setpoint | `A9.source_stamps` |
| `stamp_stop_at_read` | setpoint | `A9.source_stamps` |
| `gripper_opens_on_estop` | setpoint, gripper | `E2.estop_holds` |
| `gripper_accepts_out_of_range` | setpoint, gripper | `E3.malformed_refused` |
| `gripper_ignores_estop` | setpoint, gripper | `E2.estop_holds` |

The gripper cases run the setpoint stand-in with its fake gripper (`REF_END_EFFECTOR=gripper`, first order with a
0.2 s time constant, starting at 0.5) and `--end-effector gripper`; `gripper_ignores_estop`'s gripper is faster
(0.1 s), keeps closing on estop and never ends its command `failed`, so it is closed and still before the hold is
judged. Two more good cases must have no FAIL:
`good_setpoint_gripper`, and `gripper_object` (`REF_GRIPPER_OBJECT=0.4`, an object in the gripper: the close ends
`blocked`).

A bad case counts only as evidence: the target check's scenario (`stop` for `A9.source_stamps`, which judges every scenario) ran with dora exit 0 and left a non-empty record
and truth log, the check did not fail for lack of data, and `A2.state_format` PASSed. A bad stand-in that crashed
(for example on a renamed `REF_FAULT`) is reported as not caught.

The faults common to both modes run in setpoint mode (one run each, to keep the selftest short). The reference
arm `dora_moveit/dora_moveit/conformance/ref_arm_package/arms/ref_arm.arm.yaml` (in the reference arm package) is invented test data, not any
real hardware.

## Files

| Path | Content |
|---|---|
| `run.py` | Runner: dataflows, `dora run`, judging, report |
| `probe.py` | The probe node |
| `scenarios.py` | Scenario scripts and the script player |
| `checks.py` | `Recording`, `CheckResult`, the checks and their registry `CHECKS` |
| `selftest.py` | Self-test against the reference stand-ins |
| `dora_moveit/tests/conformance/arm_l1/` | `test_checks.py`, `test_scenarios.py` (fast, synthetic); `test_selftest.py` (marked `dora`, the real selftest; skipped without dora 1.1.x) |

Tests: `env -u PYTHONPATH -u AMENT_PREFIX_PATH .venv/bin/python -m pytest -q -p no:cacheprovider dora_moveit/tests/conformance/arm_l1`
(add `-m "not dora"` to leave out the selftest).
