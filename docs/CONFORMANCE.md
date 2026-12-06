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
`module` (as `python -m`) or `path`, `args`, `env` and `mode`, in `<work>/L1`. `--set` is passed on with A2's
meaning. Check ids are L1's `A1.*`–`A8.*`, plus `E1.*`–`E4.*` for an adapter that declares a gripper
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

## Test fixtures

`dora_moveit/dora_moveit/conformance/ref_arm_package/` is a made-up arm packaged as a real one is; every check passes on it.
`dora_moveit/tests/conformance/fixtures/bad_packages/<name>/` are copies of it with one change each, one target check per copy;
`dora_moveit/tests/conformance/fixtures/stand_ins/` are bad sim adapter nodes for L2.
