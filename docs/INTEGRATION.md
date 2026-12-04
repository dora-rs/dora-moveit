# Integrating an arm with dora-moveit

An arm comes to dora-moveit as a **robot package**: a directory (usually its own repository) with a package
manifest, the arm's description and the hardware node that drives it. dora-moveit itself is not changed.

This document grows with the hardware-decoupling work. It covers the package manifest and connecting an arm
controller now; further conformance levels and the manipulation API are added as they land.

| Interface | Version | Defined in |
|---|---|---|
| Arm description | 1.0 | [`ARM_DESCRIPTION.md`](ARM_DESCRIPTION.md) |
| Package manifest | 1.1 | this document |
| Port types | 2.0 | [`contracts/port_types.yaml`](../contracts/port_types.yaml) |
| Arm controller contract | 1.0 | [`ARM_CONTROLLER_CONTRACT.md`](ARM_CONTROLLER_CONTRACT.md) |

The versions this dora-moveit has are in [`contracts/versions.yaml`](../contracts/versions.yaml); the rules for
changing them are in [`contracts/README.md`](../contracts/README.md).

## Package manifest

`dora_moveit_package.yaml` at the package root:

```yaml
manifest_version: "1.0"
package: my-arm-dora-node
requires:                              # interface versions this package needs
  arm_description: ">=1.0,<2"
  port_types: ">=2.0,<3"
  arm_controller_contract: ">=1.0,<2"
verified:                              # combinations someone accepted (a record; optional)
  - core: {repo: <dora-moveit repository URL>, commit: <commit>}
    package_commit: <commit of this package>
    date: 2026-12-02
    levels: "<what was run, e.g. L0-L2 in simulation>"
    report: <path or URL of the report>
provides:
  arms: {my_arm: arms/my_arm.arm.yaml}  # arm name -> description file, inside the package
```

| Key | Required | Meaning |
|---|---|---|
| `manifest_version` | yes | `"MAJOR.MINOR"` of this format. The major must equal dora-moveit's; a newer minor is rejected. |
| `package` | yes | The package's name. |
| `requires` | yes | Interface name → version range. Ranges are comma-separated clauses `>=`, `>`, `<=`, `<`, `==` with `MAJOR` or `MAJOR.MINOR` (`<2` means `<2.0`). Anything else (`^1.0`, `1.x`, an empty string) is an error, never "satisfied". |
| `verified` | no | Accepted combinations of a dora-moveit commit and a package commit. **Records only**: dora-moveit never reads them to decide compatibility. |
| `provides.arms` | yes | Arm name → path of an arm description, relative to the package root. A path that leaves the package is rejected. |
| `provides.adapters` | no (1.1) | Adapter nodes the dataflow renderer can place; see "Manifest 1.1" below. |
| `provides.apps` | no (1.1) | Application nodes, with the variables a run may set. |
| `provides.fragments` | no (1.1) | Fragment name → YAML file with extra nodes, relative to the package root. |
| `provides.flows` | no (1.1) | Named presets: an adapter, an app, fragments, variable settings, planner and backbone. |

Unknown keys are errors, with the key named.

### Manifest 1.1: adapters, apps, fragments, flows

The four new keys are optional: a 1.0 manifest loads unchanged (`Package.adapters` and the others are empty). A
package that wants a generated dataflow declares them; without `provides.adapters` the renderer reports that the
package declares no adapter nodes.

```yaml
manifest_version: "1.1"
provides:
  arms: {my_arm: arms/my_arm.arm.yaml}
  adapters:
    my_arm_real:
      arm: my_arm                      # a name in provides.arms
      kind: real                       # real | fake | sim | read (read: observes only, never enables)
      mode: setpoint                   # setpoint | trajectory; not allowed when kind is read
      path: nodes/my_arm.py            # or module: <python module>; exactly one of the two
      args: ""                         # optional
      env: {MY_BUS: can, MY_ENABLE: "1"}
      inputs: {tick: dora/timer/millis/20}     # optional: inputs besides the contract ports
      outputs: []                      # optional: outputs besides arm_joint_state, arm_status
      tolerances: {arrival_tolerance: 0.04}    # optional: contract defaults (ContractDefaults field names)
      pinned: [MY_ENABLE]              # optional: variables that must have a value in the generated env
    my_arm_sim:
      arm: my_arm
      kind: sim
      mode: setpoint
      path: nodes/sim.py
      model: build/my_arm.xml          # kind sim: required; relative to the package root, need not exist at load
      model_build: "python tools/build_sim.py"  # optional: shown by L0 when the model is missing
  apps:
    joint_moves:
      path: apps/joint_moves.py        # or module
      uses: [move_group]               # only move_group
      vars:                            # what --set and a preset's set may change
        APP_SCALE: {default: "1.0"}
        APP_PROBE: {default: "0", values: ["0", "1"]}
  fragments: {extra: fragments/extra.yml}
  flows:
    my_arm_real: {adapter: my_arm_real, app: joint_moves, set: {APP_SCALE: "0.1"}}
    my_arm_sim:  {adapter: my_arm_sim, app: joint_moves, planner: ompl, fragments: [extra]}
```

Rules, each reported with the manifest path and the key:

- `kind` is one of `real`, `fake`, `sim`, `read`. `mode` is `setpoint` or `trajectory`, required except for `read`,
  where it must be absent.
- `path` and `module` (adapters and apps): exactly one. Paths are relative to the package root, must stay inside it
  and the file must exist. The exception is an adapter's `model`: a missing file is reported by the L0 check, not
  at load.
- `kind: sim` needs `model`.
- `tolerances` keys must be `ContractDefaults` field names; values are positive finite numbers.
- `uses` allows only `move_group`.
- A preset's `adapter`, `app` and `fragments` must name entries of the package. `planner` is `simple` (default) or
  `ompl`. `backbone` is `full` (default) or `none`; `none` needs an adapter with `kind: read`.
- A preset's `set` keys must be declared in the app's `vars`, and values must be in `values` when it is given.
- `adapters.<name>.arm` must be in `provides.arms`.

### What dora-moveit checks, in this order

1. The manifest exists and `manifest_version` is one dora-moveit reads.
2. Every `requires` entry is an interface dora-moveit has, at a version inside the range. Every unmet entry is
   reported as "the package needs X range, this dora-moveit has X version".
3. The manifest has only known keys (including those of the 1.1 entries). (After the version checks: a manifest for a newer dora-moveit may carry keys
   this one does not know, and gets the version message instead.)
4. Only then are the package's other files looked at: each `provides.arms` path must be inside the package and
   exist. An arm description is parsed when it is used (`Package.arm(name)`), and its own `version` is checked
   again against `arm_description`.

So a package written for a newer dora-moveit fails with a version message, not with a parse error deep inside a
file this dora-moveit cannot read.

```python
from dora_moveit.description.package import load_package

pkg = load_package("path/to/my-arm-dora-node")
desc = pkg.arm("my_arm")
```

### `requires` and `verified`

`requires` is what the package **needs**: checked every time it is loaded. `verified` is what someone **ran**: a
dated record of a dora-moveit commit and a package commit that passed the listed levels. A package can require
`arm_description >=1.0,<2` and have been verified only on one commit; both are true and they answer different
questions.

### Same shape as Dora Nav's manifest

A robot package for Dora Nav carries `dora_nav_package.yaml` with the same keys (`manifest_version`, `package`,
`requires`, `verified`, `provides`). A robot with both a mobile base and an arm keeps both manifests in one
repository, one per stack:

```
my-robot-dora-node/
  dora_nav_package.yaml       # requires Dora Nav interfaces, provides robots / drivers
  dora_moveit_package.yaml    # requires dora-moveit interfaces, provides arms
  arms/my_arm.arm.yaml
  ...
```

Each stack checks only its own manifest against its own `contracts/versions.yaml`; there is no shared version
registry. A base-only robot has only `dora_nav_package.yaml`; an arm-only one has only `dora_moveit_package.yaml`.

## Connecting an arm controller

The core never drives motors itself. Its trajectory executor sends commands through the safety gate `arm_gate` to
the package's **adapter node**, which talks to the hardware and keeps the arm controller contract
([`ARM_CONTROLLER_CONTRACT.md`](ARM_CONTROLLER_CONTRACT.md): ports, messages, stop / estop / release, defaults).
This section is the order of work; the contract document is the reference.

### 1. Choose a mode

| Mode | The adapter receives | Choose it when |
|---|---|---|
| `setpoint` | A stream of joint targets, one per executor tick (for example every 20 ms), each valid for `expires_in` (0.1 s by default, at most 1.0 s) | The drive takes position targets you can stream (servo or position mode). The core times the motion; the adapter follows the latest target and stops the arm when targets stop coming |
| `trajectory` | One timed path per motion | The controller has its own trajectory follower (a controller box or vendor SDK that executes a list of points). The adapter reports `execution` and may say `succeeded` only after measured arrival. Not yet handled: when the executor itself gives up (`no_feedback`, `not_arrived`, or a replacing trajectory it refuses), no `stop` is sent, so the controller runs the old trajectory to its end; see the contract's "Core side" |

In trajectory mode, when the executor reports `failed` on its own (`no_feedback`, `not_arrived`, or a running
trajectory replaced by one the executor refuses), dora-moveit does not yet send `stop` to the adapter: the
controller finishes the trajectory it holds (bounded by that trajectory and its `goal_time_tolerance`). Sending a
`stop` there is planned before the first trajectory-mode package; until then call `stop()` after a failed `go()`
if the arm must be still at once.

The mode is fixed by the package. Set the executor to match: `ARM_CONTROLLER_MODE=setpoint|trajectory` and, for
trajectory mode, `ARM_CONTROLLER_TIMING=exact` (follow the point times) or `controller` (the times are a hint; the
controller retimes within its limits). The executor times trajectories from the arm description's velocity and
acceleration limits scaled by `EXEC_VELOCITY_SCALE` and `EXEC_ACCEL_SCALE` (0.5 by default); an arm that needs a
wider arrival tolerance than 0.02 rad sets `ARRIVAL_TOLERANCE` (all variables: `ExecutorConfig.from_env` in
`dora_moveit.trajectory_execution.trajectory_executor`).

Every execution starts from the measured position. An arm resting on its hard stop may read a little outside a
joint limit, and a planner that interpolates from that reading puts its first waypoints just as far out. The
executor clamps a start reading at most `START_LIMIT_TOLERANCE` (0.05 rad, the contract's `start_limit_tolerance`)
outside a limit to that limit, and for that joint and that limit only, it clamps waypoints past the limit by at
most the same amount. Any other waypoint past a limit, and anything further out, fails the execution
(`start_out_of_limits:<chain>.<joint>` or `waypoint_out_of_limits`) and nothing is sent.

### 2. Implement the adapter

Follow "What the adapter must do" and the checklist in [`ARM_CONTROLLER_CONTRACT.md`](ARM_CONTROLLER_CONTRACT.md).
Joints are addressed by the chain and joint names of the package's arm description; the adapter reads the same
description (`ROBOT_DESCRIPTION`). `dora_moveit.controller.messages` has the message codec and the defaults. A
setpoint-mode adapter can keep its stop, estop, release, expiry and limit rules in
`dora_moveit.controller.adapter_core.SetpointAdapterCore` and only add the hardware I/O; the reference stand-ins
(`dora_moveit.controller.reference_setpoint`, `reference_trajectory`) and the MuJoCo adapter in
[`dora-mujoco`](../dora-mujoco/) are working examples. Add `arm_controller_contract: ">=1.0,<2"` to the
manifest's `requires`.

### 3. Wire it: executor → gate → adapter

The tick rates below are example rates (`dora/timer/millis/<n>`); choose your own within the rules after the
block.

```yaml
  - id: my_arm                            # the adapter (role arm[my_arm])
    path: my_arm_adapter.py
    inputs:
      tick: dora/timer/millis/10                # example: the adapter's control cycle
      joint_setpoint: arm_gate/joint_setpoint   # trajectory mode: joint_trajectory: arm_gate/joint_trajectory
      stop: arm_gate/stop
      estop: arm_gate/estop
      release: arm_gate/release
    outputs: [arm_joint_state, arm_status]
    env: {ROBOT_DESCRIPTION: arms/my_arm.arm.yaml}
  - id: arm_gate
    path: <dora-moveit>/dora_moveit/dora_moveit/safety/arm_gate.py
    inputs:
      setpoint_in: trajectory_executor/setpoint_out   # trajectory mode: trajectory_in: trajectory_executor/trajectory_out
      stop_request: app/stop_request
      estop_request: app/estop_request
      release_request: app/release_request
      arm_status: my_arm/arm_status
      tick: dora/timer/millis/50                # example: gate_status heartbeat and stop / estop re-sends
    outputs: [joint_setpoint, stop, estop, release, halt, gate_status]
    env: {ROBOT_DESCRIPTION: arms/my_arm.arm.yaml, ARM_GATE_MODE: local}
  - id: trajectory_executor
    path: <dora-moveit>/dora_moveit/dora_moveit/trajectory_execution/trajectory_executor.py
    inputs:
      trajectory: planner/trajectory
      arm_joint_state: my_arm/arm_joint_state
      arm_status: my_arm/arm_status
      halt: arm_gate/halt
      tick: dora/timer/millis/20                # example: one setpoint per tick in setpoint mode
    outputs: [setpoint_out, execution_status]           # trajectory mode: trajectory_out
    env: {ROBOT_DESCRIPTION: arms/my_arm.arm.yaml, ARM_CONTROLLER_MODE: setpoint}
```

Tick rates:

- **Executor.** In setpoint mode it sends one setpoint per tick, and each expires after `expires_in`
  (`SETPOINT_EXPIRY_S`, 0.1 s by default). The tick must be well under that expiry, or one late tick brakes the
  arm mid-path: 20 ms gives five ticks of margin and is what the contract's defaults assume. The in-tree MuJoCo
  flows under `examples/` tick the executor at 50 ms (two ticks of margin; enough in simulation on one machine),
  `lm3_mujoco.yml` at 20 ms. For a real arm use 20 ms, or raise `SETPOINT_EXPIRY_S` (at most 1.0 s) together with
  a slower tick.
- **Gate.** Its tick paces the `gate_status` heartbeat (at least every 0.2 s) and the re-sending of a
  `stop` or `estop` the adapter has not yet reported (every 0.2 s); 50 ms, as in the in-tree flows, is enough.
- **Adapter.** Its control cycle must give `arm_joint_state` at 20 Hz or more.

The adapter's `arm_joint_state` also feeds the planning scene (`robot_state`), the IK solver (`joint_state`) and
`MoveGroup` (`arm_joint_state`); `MoveGroup` takes `gate_status` and sends the gate's three requests. Nothing
reaches the adapter except through the gate. `<dora-moveit>` is the core checkout, relative to the dataflow file
(or run the nodes as `path: python` with `args: -m dora_moveit.safety.arm_gate` and `-m
dora_moveit.trajectory_execution.trajectory_executor`). The in-tree dataflows under [`examples/`](../examples/) are wired
this way.

`ARM_GATE_MODE` says who owns the arm's estop latch:

- `local` (default): dora-moveit does. An `estop_request` latches the gate and is forwarded; a `release_request`
  is forwarded while latched, and the gate unlatches when the adapter answers that release `done`.
- `external`: the machine does (for example a robot-wide safety node that also stops a mobile base). The gate
  still forwards `estop_request` and latches on any estop the adapter reports, but it never forwards a release; wire
  the adapter's `release` input from the machine's owner instead. The gate unlatches when the adapter's `estop`
  clears.

### 4. Run L1 against fake hardware

L1 runs the adapter in a real dora dataflow next to a probe and judges what it reports against what the arm
actually did. The adapter runs on the package's **own fake hardware**, never the real arm; the fake (or the
adapter) writes the actual joint positions to the truth log named by `ARM_TRUTH_LOG`.

```bash
# the adapter as a dora node path
.venv/bin/python tools/conformance/arm_l1/run.py --adapter my_arm_adapter.py \
    --mode setpoint --description arms/my_arm.arm.yaml --work /tmp/my_arm_l1 \
    [--env K=V ...] [--set K=V ...] [--only <check id prefix>]

# the adapter as a Python module
.venv/bin/python tools/conformance/arm_l1/run.py --adapter "python -m my_robot.arm_adapter" \
    --mode trajectory --description arms/my_arm.arm.yaml --work /tmp/my_arm_l1
```

On a real arm, run with `--confirm-each`: it names each scenario and waits for Enter before starting it (`q`
stops), so the previous scenario's stop can finish first.

`--env` goes to the adapter only (use it to select the fake hardware). The run prints one line per check and
`level: L1 PASS|FAIL` (plus `(overridden: ...)` when `--set` was used), writes `report.json` under `--work`, and exits 0 when no check failed. Scenarios, checks and
the truth log format: [`tools/conformance/arm_l1/README.md`](../tools/conformance/arm_l1/README.md).

The checks use the contract's default tolerances unless overridden with `--set K=V` (repeatable; any field of
`ContractDefaults`, a finite positive number). An arm that cannot meet a default (for example arrival within
0.02 rad) runs with the wider value, e.g. `--set arrival_tolerance=0.04`, and sets the same value for the executor
(`ARRIVAL_TOLERANCE`). The report then carries `defaults_overridden` and a level such as
`L1 PASS (overridden: arrival_tolerance=0.04)`, so a relaxed pass is never mistaken for a default one. Record a
passing run under `verified` in the manifest.

### 5. Write down the remaining risks

L1 does not cover everything the hardware does. Before any real-arm test the package writes, and the user
accepts, at least:

- **Link loss.** The adapter must report `fault: link_lost` and latch an estop (contract item 17), but what the
  motors do once the link is gone is hardware behaviour: they keep holding the last command, or they time out and
  disable and the arm falls under gravity. State which one, and after how long.
- **A killed adapter.** If the adapter process dies or its host loses power, nothing sends a stop. State the
  drive's own command timeout, or that it has none and keeps executing the last command.
- **Estop is not a brake.** The contract's estop is a software stop through the adapter. If the hardware's
  "stop" only damps or holds with motor torque (no mechanical brake, no power cut), say so, and what happens when
  torque is lost. It does not replace the machine's hardware emergency stop.
- **Changed tolerances** (the `--set` values and why) and every L1 check that fails or is skipped for the arm, with the reason.
- **What L1 does not check, or checks only in part** (contract checklist items 12, 15, 17, 18): restart while
  latched (item 12; L1 checks the latch, not a restart); refusal of bad names, non-finite values and a bad
  `expires_in` (item 15: L1 checks it only in part, with an out-of-limit value, `A7.limits_refused`); link loss
  (17); motor behaviour on link loss (18). Say how the package covered each one, or that it did not.
