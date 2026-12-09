# Arm package conformance

`dora-moveit-check check` proves that an arm package fits the core, in levels. All levels up to `--level` run. Each level builds on
the one before: the level reached is the highest one whose checks all PASS with every level below it also PASS (a
SKIP counts as not passed, exactly as a FAIL does).

The old form, `python tools/conformance/run.py check ...`, still works in a source checkout (it forwards to the package).
The reference arm is addressed as `--package builtin:ref_arm`.

```
dora-moveit-check check --package DIR [--package DIR ...] --arm ARM --level 0|1|2 \
    --workspace DIR [--work DIR] [--report FILE] [--set NAME=VALUE ...]
```

It prints one line `<PASS|FAIL|SKIP> <id> <detail>` per check, then `level: L<n>` (`none` when L0 is not
reached). Exit 0: the requested level was reached; 1: not reached; 2: usage error. The report is
`<work>/report.json` (`--work` defaults to `<workspace>/conformance/<arm>`; `--report FILE` copies it).
`--set` overrides a contract default, with the same names as `arm_l1/run.py --set`; the ones the executor reads are
also applied to the L0 renders.

## L0: static, no dora (this tool, `arm_check/static_checks.py`)

| id | proves |
|---|---|
| `static.manifest` | each package loads: manifest version, `requires`, known keys, paths inside the package and present |
| `static.description` | the arm's description loads; named poses are inside the limits |
| `static.adapters` | the arm has a `fake` adapter; every adapter's `module`/`path` is found, `mode` is legal; a `sim` adapter's model file exists (else the message gives its `model_build`) |
| `static.apps` | app paths/modules exist, `uses` is legal, `vars` defaults are among their `values` |
| `static.render` | every manifest flow, plus the arm's fake and sim adapters, renders in memory into a valid dataflow (sources and outputs exist, ids unique); FAIL when no flow can be rendered at all (for example a package that declares no app) |
| `static.safety_wiring` | in every rendered flow: the arm's command inputs come only from `arm_gate`; no `arm` input comes from another core node (`planning_scene`, `planner`, `ik_solver`, `trajectory_executor`, `app`; timers, fragment nodes and the gate's other outputs are allowed); only `arm` reads the gate's command outputs; only the gate reads the executor's setpoint/trajectory; no non-core node feeds a core node; no command port in a `backbone: none` flow (`check_safety_wiring(dataflow)`, in `dora_moveit.render.wiring`; the renderer runs it too and refuses such a flow, so a package that wires one fails `static.render`) |
| `static.ports` | every port the core backbone connects is in `dora_moveit/dora_moveit/contracts/port_types.yaml` and not deprecated |
| `static.safety_env` | each variable an adapter lists in `pinned` is written, with a value, in the rendered `arm` env (`check_safety_env`); every `kind: read` adapter of the arm pins at least one variable (its enable); a `kind: real` adapter that pins nothing is a note in the PASS detail |
| `static.core_untouched` | the core is unchanged by the whole run (L0, and the dora runs of L1 and L2): `git status --porcelain --untracked-files=all` before L0 and after the last level (file mtimes when it is not a git checkout); for an installed core it watches the installed `dora_moveit` and `dora_mujoco` package files; printed last |

Known limit of `static.safety_wiring`: a fragment node may read core outputs (`planner/trajectory`, `app/...`) and
re-emit them to an input the adapter declares; the check does not follow data through a fragment. Fragments are
package code and are trusted like the adapter.

## L1: the adapter against the contract, fake arm (dora)

`--level 1` runs the L1 runner (`arm_l1/run.py`, see `CONFORMANCE_L1.md`) against the arm's `kind: fake` adapter: its
`module` (as `python -m`) or `path`, `args`, `env` and `mode`, in `<work>/L1`, with a lossless probe
(`--lossless-probe`: the adapter is a fake, so it may wait for the probe; see "The probe's transport" in
`CONFORMANCE_L1.md`). `--set` is passed on to the L1 runner, with its meaning there. Check ids are L1's `A1.*`–`A9.*`, plus `E1.*`–`E4.*` for an adapter that declares a gripper
(`end_effector: {kind: gripper}`; SKIP otherwise); the L1 report goes verbatim under `levels.L1`, and L1 counts as PASS
when no check FAILs (as in the L1 runner, a check of the other mode is SKIP).
No fake adapter: one `SKIP L1` with the reason.

L1's `expiry` scenario (`A4.expiry_stop`) streams a step of `v` × (0.3 s + `setpoint_expiry_s` + 0.1 s) + 0.15 rad per joint toward the middle (`v` = the joint's velocity limit; 20 % of the range where there is none), so every joint is still more than 0.1 rad from the target when the check looks, and no further than that is driven; see `CONFORMANCE_L1.md`.

## L2: MuJoCo end to end (dora, dora-mujoco)

`--level 2` renders the arm's `kind: sim` adapter with the core backbone and the core's own L2 app
(`arm_l2/app.py`, MoveGroup), so every package is driven the same way, writes it to
`<workspace>/flows/l2_<arm>/`, runs it and judges the app's record (`<work>/L2/record.jsonl`, next to `dora.log`).

| id | scenario | PASS when |
|---|---|---|
| `L2.boot_still` | 3 s after MoveGroup connects, no request | no joint moved `still_position_eps` + 0.002 rad (sim noise margin) or more |
| `L2.reach` | `go()` to every named pose, then each joint 20 % of its range toward the middle, at most 0.5 rad from where it is (`OFFSET_CAP_RAD`; L1's rule, one shared function) | every `go()` returned True and the measured error after it is below `arrival_tolerance` |
| `L2.stop` | `go(wait=False)` toward a far point (the 25 % / 75 % point of each range, whichever is farther, at most 1.0 rad from the start: `FAR_CAP_RAD`), `stop()` a third of the way | the arm was moving, `stop()` returned True within `stop_confirm_timeout_s`, no motion in the 0.5 s after |
| `L2.estop` | `estop()`, then `go()` (the same capped 20 % target) | `go()` returned False and the arm did not move |
| `L2.release` | `release()`, then the same `go()` | both returned True |
| `L2.shutdown` | the app ends; the backbone runs on timers, so 2 s later the dataflow gets SIGINT, as Ctrl-C | `dora run` exited 0 within 10 s of the app's end, no Python traceback in `dora.log`, no app error |

The executor runs with the sim adapter's `tolerances` and the `--set` values it reads; the judge (and the app's
own wait for `stop()`, via `L2_STOP_CONFIRM_TIMEOUT_S`) uses the contract defaults with only `--set` applied, so a
package cannot loosen its own bar. An unexpected error inside L1 or L2 makes that level FAIL with the error as
detail; `report.json` is still written. No sim adapter, or one in `trajectory` mode: all six are SKIP with the
reason.

## Selftest

`python -m dora_moveit.conformance.selftest [--level 0|2] [--case NAME]`: the reference package passes L0 and L2; each
bad package in `dora_moveit/tests/conformance/fixtures/bad_packages/` fails its target L0 check; each bad sim stand-in in
`dora_moveit/tests/conformance/fixtures/stand_ins/` (`sim_frozen`: never moves, `L2.reach`; `sim_no_stop_confirm`: a stop stays `issued`,
`L2.stop`) replaces the sim adapter's node through `arm_l2.suite.run_l2(sim_override=...)` (not a `dora-moveit-check`
option) and fails its target L2 check. L1's selftest stays `arm_l1/selftest.py`. Both selftests run only from a source checkout: their fixtures (bad packages, stand-in simulators) live in the test directory and are not in the installed package.

## Report

`report.json`: `tool, core_commit, core_commit_source, core_version, packages[{name, path, commit}], arm, requested_level, level,
levels{L0{checks}, L1, L2}, renders{flow: render id}, overrides, work, workspace` (`core_commit_source` is `git` for a checkout, `direct_url` when the core was installed from a git dependency and the commit is the one pip recorded, or null, in which case `core_version` identifies the core; `commit` is null for a package
that is not a git checkout; a level that was not run is null). `levels.L1` is the L1 runner's report plus
`package_adapter`. `levels.L2`: `adapter, package, sim_override, defaults_overridden, flow, render_id, record,
dora_log, wall_s, exit_code, stopped, checks` (without a usable sim adapter: `skipped, checks`); `renders` also holds
the L2 flow (`l2_<arm>`).

## `arm-api`: the arm command interface on a running arm (dora)

`dora-moveit-check arm-api` drives the `arm_command` app ([`ARM_API.md`](ARM_API.md)) over its two UDP ports, as a
client would, on the arm's own adapters. It is separate from the levels: it is not part of `check --level 2`, and its
result does not change the level of any arm package.

```
dora-moveit-check arm-api --package DIR [--package DIR ...] --arm ARM --workspace DIR [--work DIR] \
    [--operator-port N] [--app-port N]
```

`builtin:arm_command` is added to the packages when it is not among them. Two dataflows run, one after the other,
each the adapter with the core backbone and `arm_command`:

- **the motion run**, on the arm's sim adapter (the one L2 uses: the first `kind: sim` adapter, setpoint mode), with
  both ports on: the ten motion checks below, in order, each on the arm as the check before left it;
- **the fake run**, on a fake adapter (the first `kind: fake` adapter that declares a gripper, else the first
  `kind: fake` adapter) with `ARM_API_APP_PORT=off`: the app port is really off, and the gripper checks run on the
  operator port.

Ports: unless `--operator-port` / `--app-port` give them, the suite picks free loopback ports (it binds port 0) and
passes them to `arm_command` with `--set ARM_API_OPERATOR_PORT=...` / `ARM_API_APP_PORT=...`, so a running dataflow on
the default ports 9988 / 9989 is never touched. The operator port is the same in both runs; the motion run's app port
is where the fake run checks that nothing answers.

A run is up when `capabilities` answers on the operator port and `status` has fresh `joints` and `gate`, within 120 s;
when it is not, every check of that run FAILs `not run: <why>`. Once up, and before its checks, each run exercises
every path once, untimed, because the first message on each output after start can take about a second longer:
the motion run sends a plan-only motion, a plan-only `move_pose` to the current tool position, a motion that it
stops once it is executing, then `estop` and `release`; the fake run sends one `gripper_close` when its adapter
declares a gripper. These go to the operator port with a 5 s reply timeout (motion ids `aa-warm-<n>`), each followed
by a wait of at most 30 s until it has ended (or latched, or unlatched). A warm-up that fails makes every check of
its run FAIL `not run: warm-up: <why>`. The time limits below are unchanged by it.

Joint samples come from `status`, asked every 0.1 s; "still" means every joint's range over the samples is at most
`still_position_eps` + 0.002 rad (the L2 sim noise margin), "at the target" within `arrival_tolerance` + 0.002 rad. A
motion target is the named pose farthest from the current joints (largest single-joint distance), or, when none is at
least 0.3 rad away, each joint moved 20 % of its range toward the middle of its range. Every motion the suite starts has
its own readable `motion_id` (`aa-<check>-<n>`), so a record and the dora log can be matched, and a check that starts a
motion first waits (at most 30 s) until the motion before it has ended. Replies must arrive within 1 s.

| id | run | proves (time limits) |
|---|---|---|
| `arm_api.capabilities` | motion | `capabilities` has every field with the right type and value: `api`, `version`, a version-4 UUID `instance_id`, `resources` matching `end_effector`, chains, joint limits and named poses as in the description, every command with its ports, `limits`, the contract defaults as `tolerances`, `frames`, `units`, the picked `ports`; `description_sha256` recomputed from the package's description; the same reply on both ports |
| `arm_api.status` | motion | `status` has its shape, the `instance_id` of `capabilities`, the joint names in description order, nothing `stale`, the gate not latched with `gate.stop` and `gate.estop_state` present |
| `arm_api.plan_only` | motion | a plan-only motion to a target ends `SUCCEEDED`, `executed` false, a plan of 2 or more points whose `final_joints` are within 1e-3 rad of the target (within 30 s); the arm is still from the request until 1 s after the end |
| `arm_api.move_named` | motion | `move_named` to the named pose farthest away ends `SUCCEEDED`, `executed` true (within 30 s), with the joints at the pose; the tool position there is kept for `arm_api.stop_during_plan` |
| `arm_api.busy` | motion | while a motion started on the app port is active, `move_named` on the operator port is `busy` |
| `arm_api.stop_mid_move` | motion | `stop` on the app port 0.3 s after that motion is seen executing: within 1 s it is `CANCELED` `user` with `executed` true; within `stop_confirm_timeout_s` + 0.2 s `status.gate.stop.state` is `confirmed`; 2 s after the stop the record is unchanged, the arm is still over the last 0.5 s and not at the target |
| `arm_api.stop_during_plan` | motion | `move_pose` (to the kept tool position) and `stop` sent back to back from one socket: the motion is `CANCELED` `user` with `executed` false; for 2 s the record is unchanged and the arm is still |
| `arm_api.estop_app_port` | motion | `estop` on the app port 0.3 s into an executing motion: within 1 s `status.gate.latched` is true and the motion is `CANCELED` `estop`; within `stop_confirm_timeout_s` + 0.2 s `status.gate.estop_state` is `confirmed` |
| `arm_api.refused_while_latched` | motion | while latched, `move_named` is `estop_active` on both ports and the arm is still for 1 s; when `status.gate.latched` is not true first, it FAILs `not run: the gate is not latched` and sends no motion |
| `arm_api.release_ports` | motion | `release` on the app port is `not_allowed` and the gate stays latched; on the operator port it is `ok` and the gate is unlatched within 3 s; then `move_named` to the pose of `arm_api.move_named` ends `SUCCEEDED` (within 30 s) |
| `arm_api.app_port_off` | fake | `capabilities.ports` has `app` null and the picked operator port; a `status` sent to the motion run's app port gets no reply within 1 s; `capabilities` passes the `arm_api.capabilities` judge with that app port null, and its `instance_id` differs from the motion run's (a new process) |
| `arm_api.gripper` | fake | `capabilities` declares the gripper (`end_effector`, `resources`, the gripper verbs) and `status.gripper` is reported; `gripper_open` ends `SUCCEEDED` `reached`, `gripper_close` `SUCCEEDED` `reached` or `blocked` (within 30 s each) |
| `arm_api.gripper_busy` | fake | `gripper` 0.5 and `gripper` 1.0 sent back to back from one socket: the second is `busy`, the first ends `SUCCEEDED` |

SKIP: the ten motion checks when the arm has no usable sim adapter (none, or a trajectory-mode one, as for L2); the
three fake-run checks when it has no fake adapter; `arm_api.gripper` and `arm_api.gripper_busy` when the fake adapter
declares no gripper. Each SKIP gives the reason, and no dataflow starts for a run that is skipped.

The flows are written to `<workspace>/flows/arm_api_<arm>/` and `<workspace>/flows/arm_api_fake_<arm>/`. The report
is `<work>/arm_api/report.json` (`--work` defaults to `<workspace>/conformance/<arm>`): `arm, flows{name: render id},
ports{operator, app}, runs[{flow, adapter, exit_code, stopped, tracebacks, dora_log}], checks[{id, status, detail}]`;
each run's dora log is `<work>/arm_api/<flow>.dora.log`. Each dataflow is stopped as Ctrl-C would stop it (one
SIGINT; SIGTERM after 20 s, SIGKILL 5 s later).

It prints one line `<PASS|FAIL|SKIP> <id> <detail>` per check, then `arm_api: PASS` (no check FAILs and at least one
motion check ran; other SKIPs are allowed) or `arm_api: FAIL`. When all ten motion checks are SKIP it prints one more
line, `no motion check ran: ...`, before `arm_api: FAIL`: the interface was not tried on the arm. Exit 0: PASS; 1:
FAIL; 2: usage error (bad arguments, packages that do not load, an arm not in them, equal ports) or dora not found;
130: interrupted (the running dataflow is stopped, no report is written).

## `arm-exec`: arm-exec/2 on a running arm (dora)

`dora-moveit-check arm-exec` drives `arm_command` in managed mode over arm-exec/2 ([`ARM_EXEC.md`](ARM_EXEC.md)),
as a robot gateway would, on the arm's fake adapter. Like `arm-api`, it is separate from the levels and changes no
package's level.

```
dora-moveit-check arm-exec --package DIR [--package DIR ...] --arm ARM --workspace DIR \
    --health-ttl-ns N --lease-ttl-ns N [--port N] [--operator-port N]
```

`--health-ttl-ns` and `--lease-ttl-ns` are the config's `health_max_ttl_ns` and `lease_max_ttl_ns`. They are
required and have no default, because they are an operator's safety values. The values in this document and in the
tests (1 s and 2 s) are synthetic test values for the reference arm, not a recommendation. The suite refuses a value
below 200 ms (exit 2): it has to pulse and renew several times per TTL over a 50 ms tick. This is a limit of the
suite, not a default.

One dataflow runs: the fake adapter (the first `kind: fake` adapter that declares a gripper, else the first
`kind: fake` adapter) with the core backbone and `arm_command`. `builtin:arm_command` is added to the packages when
it is not among them. The flow is rendered with `ARM_API_APP_PORT=off`, `ARM_API_OPERATOR_PORT` and
`ARM_EXEC_CONFIG`. The config file is `<workspace>/conformance/<arm>/arm_exec/arm_exec_config.json`, written with
mode 0600 and removed after the run. It holds:

- a random token per run, which is never printed or written to the report;
- `robot_id` `conformance.<arm>`;
- the adapter's `resources`;
- `simulated` true;
- `max_pending` 16 and `max_motions` 32;
- the two TTLs.

Unless `--port` / `--operator-port` give them, both ports are free loopback ports the suite picks. A dataflow on the
default ports 9988 / 9989 is never touched.

**Start-up.** The flow is up when `describe` answers `ready` within 120 s; otherwise every step FAILs
`not run: <why>`. The suite then sends `stop`, `estop` and `release` once each on the operator port, untimed, and
waits up to 30 s for the gate to show each one. This warm-up is needed because the first message on each output
after start can take about a second longer. The domain is latched from the start, so the warm-up changes nothing for
arm-exec/2. A warm-up that fails makes every step FAIL `not run: warm-up: <why>`.

**Keep-alives.** A background keeper sends what a gateway sends, from its own socket:

- a health pulse every 0.2 × the health TTL, valid for one TTL;
- a lease renewal every 0.25 × the lease TTL for each active motion.

The steps turn it on and off. A pulse or renewal that is refused, or that gets no reply within 3 s, fails the step
during which it happened. A renewal refused `NOT_ACTIVE` or `NOT_FOUND` just ends that motion's renewals.

**Reply checks.** Each reply must arrive within 1 s. Each one is checked against the packaged schema:

- it parses as strict JSON;
- it is an `ArmReply`;
- it carries the request's `id`, unless it is the generic `BAD_REQUEST` reply;
- when `ok`, its value is the op's kind: `Describe`, `MotionRecord`, `FenceAck` with its
  `FenceAckRevoke`/`FenceAckRetire` variant, `StopEnvelope`, `RearmResult` or `StateValue`.

A reply that fails these checks fails its step.

**How the steps run.** They run in the order below, each on the arm as the step before left it. A step that
dispatches first waits, for at most 30 s, until no motion is `ACTIVE`. Then it checks that the domain is armed at the
epoch the suite holds; if not, it FAILs `not run: ...`. Motion ids are readable (`ax-<what>-<n>`).

**Definitions.**

- **Still:** every joint's range is at most `still_position_eps` + 0.002 rad.
- **At the target:** within `arrival_tolerance` + 0.002 rad.
- **Joint positions:** read from `state` every 0.05 s.
- **The far move** of steps 7 (planned only), 8, 9, 9a and 12 is L2.stop's far point: each joint moves toward the 25 % or 75 % point
  of its range, whichever is farther, at most 1.0 rad. This makes the move long enough to be cut.
- **Unchanged and still:** for 1.5 s after the motion ends, `lookup` returns the same record, the arm is still over
  the last 0.5 s, and the arm is not at the target.

| step | id | proves (time limits) |
|---|---|---|
| 1 | `arm_exec.describe` | `describe` has `protocol` `arm-exec/2`, `simulated` true, `ready` true, `restart_required` false, `control_epoch` `"1"` and `latched` true (a new instance starts latched). It lists the capabilities `arm.motion/2`, `arm.lease/2`, `arm.fence/2` and `arm.stop_evidence/2`, plus `gripper.motion/2` with a gripper. Its binding's `resources` equal arm_api's, `backend_instance` is arm_api's `instance_id`, and `boot_id` is this host's. A request with a wrong token gets the generic `BAD_REQUEST` reply. `state` has a joint sample stamped in this boot's clock domain |
| 2 | `arm_exec.revoke_evidence` | `revoke` returns a `FenceAck` that carries the request and the next `fence_seq`; the same revoke sent again gets the same `FenceAck`. `evidence` after the fence is `STOP_PENDING` and turns positive within 10 s. The positive envelope has: the `FenceAck` as its fence; `system.stop_id` `arm-exec:f<fence_seq>:<the first 8 characters of backend_instance>`; a joint window of at least the 200 ms asked for; every joint still in the window; and a gripper role exactly when `resources` has the gripper |
| 3 | `arm_exec.rearm_health` | a health pulse valid 0.5 s beyond `--health-ttl-ns` is `REFUSED` `HEALTH`. With pulses on, `rearm` with step 2's fence returns `control_epoch` `"2"`, and the same rearm sent again gets the recorded result. For max(2 × the health TTL, 1 s) after that, `describe` says not latched at epoch 2, and at least 2 pulses were accepted |
| 4 | `arm_exec.plan_only` | the target is the named pose farthest from the current joints, which is not the start pose (`ready` on the reference arm, which starts at `home`). A plan-only `arm_named` to it ends within 30 s as `SUCCEEDED`, with `executed` false, `plan_only` true, a `plan` and no `measured`. `plan.final_joints` are within 1e-3 rad of the pose, and the arm is still from the dispatch until 0.5 s after the end |
| 5 | `arm_exec.move_measured` | `arm_named` to that pose ends `SUCCEEDED` with `executed` true (within 30 s), and the joints end at the pose. Its `measured` comes from `arm_joint_state`, sampled in this boot at or after the dispatch, with `tolerance_rad` equal to arm_api's `arrival_tolerance` and `positions` within `tolerance_rad` of `plan.final_joints` |
| 6 | `arm_exec.gripper` | a plan-only `gripper` close ends `SUCCEEDED` at once, with `executed` false and no `measured`. A close ends `SUCCEEDED` with `executed` true (within 30 s); its `measured` comes from `arm_status`, is `reached` or `blocked`, and was sampled at or after the dispatch |
| 7 | `arm_exec.retire` | a plan-only far move (the far point of step 8) ends `SUCCEEDED` with `executed` false; `retire` of it returns a `FenceAck` with the next `fence_seq` and a receipt for `arm`, and a replay gets the same `FenceAck`. The domain is not latched. `evidence` after the retire is `BACKEND_UNCONFIRMED` `NO_FENCE_STOP`, since nothing executed, so nothing is stopped |
| 7a | `arm_exec.settle_after_success` | (the settle stop) with no motion ACTIVE, `retire` of step 5's `SUCCEEDED` motion returns a `FenceAck` with the next `fence_seq`, and a replay gets the same `FenceAck`. `evidence` after it is `STOP_PENDING` and turns positive within 10 s, as in step 2 (its `system.stop_id` is the retire's fence stop), with no revoke. The record is unchanged (still `SUCCEEDED` with its `measured`), and `describe` says not latched at the same `control_epoch`. The PASS detail gives the time from the retire to the positive evidence |
| 8 | `arm_exec.cancel` | `cancel` 0.3 s after the far move is seen `executing` returns `CANCELED` `user`, `executed` true. The record is then unchanged and the arm still; the domain is not latched |
| 9 | `arm_exec.lease_lapse` | a dispatch whose lease is valid 0.5 s beyond `--lease-ttl-ns` is `REFUSED` `LEASE`, and `lookup` finds nothing for it. A far move with a lease of min(the lease TTL, 0.4 s) that is never renewed ends `ABORTED` `lease_expired`, at or after the lease's `valid_until` and within 1 s of it. The record is then unchanged and the arm still; the domain is not latched |
| 9a | `arm_exec.deadline_budget` | a plan-only probe of the far move gives its planned duration and how long planning takes on this host. The move then gets a `budget_ns` of that planning time plus 1/3 of the duration (the third at least 0.1 s) and a lease of half the budget (at least 0.15 s, at most the TTL), renewed every third of the lease. It ends `ABORTED` `deadline` with `executed` true (the deadline stopped the running move, not its plan), at or after dispatch + budget and within 1 s of it. The lease was renewed past the deadline, so the deadline ended it and not the lease. The record is then unchanged and the arm still |
| 9b | `arm_exec.deadline_past` | a dispatch whose `motion.valid_until` is 1 ms in the past is `REFUSED` `DEADLINE`, and `lookup` finds nothing for it |
| 10 | `arm_exec.health_lapse` | the pulses stop. `describe` is latched at or after the last accepted pulse's `valid_until` and within 1 s of it. A dispatch is `REFUSED` `LATCHED`, and `rearm` with the earlier revoke's fence is `REFUSED` `REVOKE_REQUIRED`. Then revoke, positive evidence and rearm arm the domain at the next epoch |
| 11 | `arm_exec.operator_motion` | on the operator port, `move_named` (and `gripper_close` with a gripper) are `not_allowed` with the reason `managed by arm-exec/2`. `capabilities` lists every motion verb with `ports` `[]`, and no motion is `ACTIVE` |
| 12 | `arm_exec.operator_estop` | `estop` on the operator port 0.3 s into an executing far move: within 1 s the record is `CANCELED` `estop` and `describe` is latched. While the estop holds, a dispatch is `REFUSED` `LATCHED` (the latch is checked first) and `rearm` is `ESTOP_ACTIVE`. After `release`, the gate is unlatched within 3 s, and `rearm` with the earlier fence is `REFUSED` `REVOKE_REQUIRED`. Then revoke, evidence and rearm arm the domain again |

**SKIP.** Without a fake adapter every step is SKIP, with the reason, and no dataflow starts. Step 6 is SKIP when the
fake adapter declares no gripper.

**Output and report.** The flow is written to `<workspace>/flows/arm_exec_<arm>/`. The report is
`<workspace>/conformance/<arm>/arm_exec/report.json`, with these fields:

```
arm, adapter, flow, render_id, ports{arm_exec, operator}, config, runs[{flow, adapter, exit_code, stopped,
tracebacks, dora_log}], checks[{id, status, detail}]
```

`config` is the config without its token. The dora log is next to the report, as `<flow>.dora.log`. The dataflow is
stopped as Ctrl-C would stop it: one SIGINT, then SIGTERM after 20 s and SIGKILL 5 s later.

The command prints one line `<PASS|FAIL|SKIP> <id> <detail>` per step, then `arm_exec: PASS` or `arm_exec: FAIL`.
PASS means no step FAILs and at least one ran. When every step is SKIP, it prints `no step ran: ...` before
`arm_exec: FAIL`.

Exit codes:

- 0: PASS.
- 1: FAIL.
- 2: usage error, or dora not found. Usage errors are: bad arguments, a TTL that is missing, not a whole number of
  ns or below 200 ms, packages that do not load, an arm not in them, or equal ports.
- 130: interrupted. The running dataflow is stopped and no report is written.

## Test fixtures

`dora_moveit/dora_moveit/conformance/ref_arm_package/` is a made-up arm packaged as a real one is; every check passes on it.
`dora_moveit/tests/conformance/fixtures/bad_packages/<name>/` are copies of it with one change each, one target check per copy;
`dora_moveit/tests/conformance/fixtures/stand_ins/` are bad sim adapter nodes for L2.
