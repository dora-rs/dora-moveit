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

`--level 1` runs A2's L1 (`arm_l1/run.py`, see `CONFORMANCE_L1.md`) against the arm's `kind: fake` adapter: its
`module` (as `python -m`) or `path`, `args`, `env` and `mode`, in `<work>/L1`, with a lossless probe
(`--lossless-probe`: the adapter is a fake, so it may wait for the probe; see "The probe's transport" in
`CONFORMANCE_L1.md`). `--set` is passed on with A2's meaning. Check ids are L1's `A1.*`–`A9.*`, plus `E1.*`–`E4.*` for an adapter that declares a gripper
(`end_effector: {kind: gripper}`; SKIP otherwise); the L1 report goes verbatim under `levels.L1`, and L1 counts as PASS
when no check FAILs (as in A2, a check of the other mode is SKIP). No fake adapter: one `SKIP L1` with the reason.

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
that is not a git checkout; a level that was not run is null). `levels.L1` is A2's L1 report plus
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

## Test fixtures

`dora_moveit/dora_moveit/conformance/ref_arm_package/` is a made-up arm packaged as a real one is; every check passes on it.
`dora_moveit/tests/conformance/fixtures/bad_packages/<name>/` are copies of it with one change each, one target check per copy;
`dora_moveit/tests/conformance/fixtures/stand_ins/` are bad sim adapter nodes for L2.
