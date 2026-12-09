# Integrating an arm with dora-moveit

An arm comes to dora-moveit as a **robot package**: a directory (usually its own repository) with a package
manifest, the arm's description and the hardware node that drives it. dora-moveit itself is not changed.

This document grows with the hardware-decoupling work. It covers the package manifest and connecting an arm
controller, rendering a dataflow and checking a package now; the manipulation API is added as it lands (the arm command interface is defined in [`ARM_API.md`](ARM_API.md)).

| Interface | Version | Defined in |
|---|---|---|
| Arm description | 1.0 | [`ARM_DESCRIPTION.md`](ARM_DESCRIPTION.md) |
| Package manifest | 1.2 | this document |
| Port types | 2.3 | [`dora_moveit/dora_moveit/contracts/port_types.yaml`](../dora_moveit/dora_moveit/contracts/port_types.yaml) |
| Arm controller contract | 1.2 | [`ARM_CONTROLLER_CONTRACT.md`](ARM_CONTROLLER_CONTRACT.md) |
| Arm command interface (arm_api) | 1.0 | [`ARM_API.md`](ARM_API.md) |

The versions this dora-moveit has are in [`dora_moveit/dora_moveit/contracts/versions.yaml`](../dora_moveit/dora_moveit/contracts/versions.yaml); the rules for
changing them are in [`contracts/README.md`](../contracts/README.md).

## Package manifest

`dora_moveit_package.yaml` at the package root:

```yaml
manifest_version: "1.1"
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
| `provides.adapters.<name>.end_effector` | no (1.2) | `{kind: gripper}`: the adapter has a gripper; see "Manifest 1.2" below. |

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

### Manifest 1.2: an adapter with a gripper

An adapter that has a gripper (an arm controller that keeps the optional `end_effector` input and `arm_status`
field of contract 1.1) declares it:

```yaml
  adapters:
    my_arm_real:
      arm: my_arm
      kind: real
      mode: setpoint
      end_effector: {kind: gripper}
```

- The value is a mapping with exactly `kind`, and `kind` is `gripper`.
- Only `kind: real`, `fake` and `sim` adapters may declare it; a `kind: read` adapter has no command input, so it is
  refused. A manifest older than 1.2 with the key is refused too (the message names `manifest_version 1.2`).
- Only then does the renderer wire the gripper path (see `docs/RENDER.md`): without the declaration the dataflow is
  exactly what it was with a 1.1 manifest. A `move_group` app of such a flow also gets
  `DORA_MOVEIT_END_EFFECTOR=gripper` in its env, so it can tell that the arm has a gripper; an app may not set that
  variable itself.
- A package that needs it requires `package_manifest: ">=1.2,<2"` and `arm_controller_contract: ">=1.1,<2"`. A 1.1
  manifest without the key loads and renders unchanged.

### Commanding an arm from outside the dataflow (`builtin:arm_command`)

dora-moveit ships one package of its own besides the reference arm: `builtin:arm_command`, an app that serves the
arm command interface ([`ARM_API.md`](ARM_API.md)) on two local UDP ports and drives the arm through MoveGroup. It
has no arm; add it next to an arm package:

```bash
dora-moveit-render --package <arm package> --package builtin:arm_command --workspace build/ws \
    --adapter <adapter> --app arm_command [--set ARM_COMMAND_WORKSPACE=...]
```

| Variable | Default | Meaning |
|---|---|---|
| `ARM_API_OPERATOR_PORT` | `9988` | The operator port (all verbs, including `release`). |
| `ARM_API_APP_PORT` | `9989` | The app port; `off` disables it. |
| `ARM_COMMAND_WORKSPACE` | empty | Optional box `xmin,ymin,zmin,xmax,ymax,zmax` (m, base frame) every planned tool point must stay in; empty means no box. |
| `ARM_COMMAND_MOTION_TIMEOUT_S` | `30` | A motion that has not ended by then is stopped and ends `ABORTED` (`timeout`). |
| `ARM_EXEC_CONFIG` | empty | Empty: standalone. A file path: managed mode for arm-exec/2 (docs/ARM_API.md, "Managed mode (arm-exec/2)"). |
| `ARRIVAL_TOLERANCE` | `0.02` | rad; set by the renderer to the executor's value for every `uses: [move_group]` app (a package may not set it) and reported as `capabilities.tolerances.arrival_tolerance`. |

The renderer wires the app's `arm_joint_state` and `arm_status` inputs (any app) in the long form `{source: ...,
queue_size: 100}`: arm-exec/2 checks the sequence numbers of both streams, and dora's default queue of 10 could drop
a message, which would read as a gap.

The gripper commands are served only when the adapter declares a gripper (`end_effector`): the renderer then tells
the app through `DORA_MOVEIT_END_EFFECTOR=gripper`. The operator port belongs to the people at the robot (it can
release a latched emergency stop): keep agents and remote callers to the app port.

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

Each stack checks only its own manifest against its own `dora_moveit/dora_moveit/contracts/versions.yaml`; there is no shared version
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
      cartesian_trajectory: app/cartesian_trajectory   # only when the app uses MoveGroup (compute_cartesian_path)
      tick: dora/timer/millis/20                # example: one setpoint per tick in setpoint mode
    outputs: [setpoint_out, execution_status]           # trajectory mode: trajectory_out
    env: {ROBOT_DESCRIPTION: arms/my_arm.arm.yaml, ARM_CONTROLLER_MODE: setpoint}
```

Tick rates:

- **Executor.** In setpoint mode it sends one setpoint per tick, and each expires after `expires_in`
  (`SETPOINT_EXPIRY_S`, 0.1 s by default). The tick must be well under that expiry, or one late tick brakes the
  arm mid-path: 20 ms gives five ticks of margin and is what the contract's defaults assume. A tick of 50 ms (two ticks of margin) is enough in simulation on one machine. For a real arm use 20 ms, or raise `SETPOINT_EXPIRY_S` (at most 1.0 s) together with
  a slower tick.
- **Gate.** Its tick paces the `gate_status` heartbeat (at least every 0.2 s) and the re-sending of a
  `stop` or `estop` the adapter has not yet reported (every 0.2 s); 50 ms is enough.
- **Adapter.** Its control cycle must give `arm_joint_state` at 20 Hz or more.

The adapter's `arm_joint_state` also feeds the planning scene (`robot_state`), the IK solver (`joint_state`) and
`MoveGroup` (`arm_joint_state`); `MoveGroup` takes `gate_status`, sends the gate's three requests, and sends Cartesian paths (`cartesian_trajectory`) straight to the executor. Nothing
reaches the adapter except through the gate. `<dora-moveit>` is the core checkout, relative to the dataflow file
(or run the nodes as `path: python` with `args: -m dora_moveit.safety.arm_gate` and `-m
dora_moveit.trajectory_execution.trajectory_executor`). The dataflows in the arm packages (`dorobot-org/dora-moveit-arms`) are wired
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

Declare the fake as an adapter with `kind: fake` in the manifest (see "Manifest 1.1") and let the conformance
runner do it:

```bash
dora-moveit-check check --package path/to/my-arm-dora-node --arm my_arm --level 1 \
    --workspace /tmp/my_arm_ws [--set K=V ...]
```

It runs L0 (the static checks), then L1 against the fake adapter's `module` or `path`, `args`, `env` and `mode`,
and prints one line per check and `level: L1` (see "Check a package" below for the whole output). Without a
`kind: fake` adapter L1 is not run: it prints one `SKIP L1 ...` line, `static.adapters` FAILs in L0, and the level
is `none` (exit 1):

```
FAIL static.adapters arm 'nope' declares no adapter of kind fake (L1 runs against it)
...
SKIP L1 arm 'nope' declares no fake adapter (kind: fake); L1 runs against it
PASS static.core_untouched <core checkout> unchanged (git status)
level: none
```

The L1 scenarios and checks are the L1 runner's: they are
in [`CONFORMANCE_L1.md`](CONFORMANCE_L1.md).

To run L1 alone, without a manifest, call the L1 runner directly:

```bash
# the adapter as a dora node path
python -m dora_moveit.conformance.arm_l1.run --adapter my_arm_adapter.py \
    --mode setpoint --description arms/my_arm.arm.yaml --work /tmp/my_arm_l1 \
    [--env K=V ...] [--set K=V ...] [--only <check id prefix>]

# the adapter as a Python module
python -m dora_moveit.conformance.arm_l1.run --adapter "python -m my_robot.arm_adapter" \
    --mode trajectory --description arms/my_arm.arm.yaml --work /tmp/my_arm_l1
```

On a real arm, run with `--confirm-each`: it names each scenario and waits for Enter before starting it (`q`
stops), so the previous scenario's stop can finish first.

`--env` goes to the adapter only (use it to select the fake hardware). The run prints one line per check and
`level: L1 PASS|FAIL` (plus `(overridden: ...)` when `--set` was used), writes `report.json` under `--work`, and
exits 0 when no check failed.

The checks use the contract's default tolerances unless overridden with `--set K=V` (repeatable; any field of
`ContractDefaults`, a finite positive number). An arm that cannot meet a default (for example arrival within
0.02 rad) runs with the wider value, e.g. `--set arrival_tolerance=0.04`, and sets the same value for the executor
(`ARRIVAL_TOLERANCE`), or declares it once as `tolerances: {arrival_tolerance: 0.04}` on its adapter, which the
renderer writes into the executor's environment (the judge does not read it; `--set` is what the judge sees). The
report then carries `defaults_overridden` and a level such as `L1 PASS (overridden: arrival_tolerance=0.04)`, so a
relaxed pass is never mistaken for a default one. Record a passing run under `verified` in the manifest.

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

## Render a flow and check a package

Two tools in the core use the manifest 1.1 declarations. Both only read the core and package checkouts and write
under a workspace directory you choose. The examples below run on the reference package
[`dora_moveit/dora_moveit/conformance/ref_arm_package`](../dora_moveit/dora_moveit/conformance/ref_arm_package/dora_moveit_package.yaml), a made-up
arm; `PKG` stands for the package directory and `WS` for the workspace. Run them with the Python that has
`dora_moveit` installed (and, for L2, `dora_mujoco`).

### Manifest 1.1 by example

The reference package's manifest, shortened:

```yaml
manifest_version: "1.1"
package: ref-arm-package
provides:
  arms: {ref_arm: arms/ref_arm.arm.yaml}
  adapters:
    ref_fake:                       # the fake hardware L1 runs against
      arm: ref_arm
      kind: fake
      mode: setpoint
      module: dora_moveit.controller.reference_setpoint
      inputs: {tick: dora/timer/millis/20}
    ref_read:                       # observes only: no command input is wired (backbone none)
      arm: ref_arm
      kind: read
      pinned: [REF_ENABLE]          # an enable-like variable the dataflow must always write explicitly
      env: {REF_ENABLE: "0"}
      module: dora_moveit.controller.reference_setpoint
      inputs: {tick: dora/timer/millis/20}
    ref_sim:                        # MuJoCo model built from the arm description
      arm: ref_arm
      kind: sim
      mode: setpoint
      module: dora_mujoco.main
      model: sim/ref_arm.xml
      env: {MODEL_NAME: "@MODEL@", SIM_INITIAL_POSE: home, MUJOCO_HEADLESS: "1"}
      inputs: {tick: dora/timer/millis/20}
  apps:
    print_state: {path: apps/print_state.py}
  flows:
    ref_fake: {adapter: ref_fake, app: print_state}
    ref_read: {adapter: ref_read, app: print_state, backbone: none}
    ref_sim: {adapter: ref_sim, app: print_state}
```

An adapter is the node called `arm` in the dataflow; an app is the node called `app`; the core's backbone
(`arm_gate`, `planning_scene`, `planner`, `ik_solver`, `trajectory_executor`) is added by the renderer and wired
as in step 3. A flow preset names an adapter and an app, and optionally `fragments` (extra nodes), `set` (values
for the app's `vars`), `planner` (`simple`, the default, or `ompl`) and `backbone` (`full`, or `none` for a `read`
adapter). Placeholders in `env` values and `args`: `@PKG@`, `@WORKSPACE@`, `@FLOW_DIR@`, `@MODEL@`. Write
package paths as `@PKG@/...`: a bare relative path in an adapter's or app's `env` or `args` is passed through
as written, and is relative to the generated flow's directory (`WS/flows/<name>`), where dora runs the nodes,
not to the package.

The `ompl` planner checks the arm against the planning scene's objects and against itself. The geometry comes
from the description's `collision` (spheres in strings along each link; with a `tool`, out to the tool point) and
`collision_margin`. A goal in collision is refused (`goal in collision: a vs b`), and so is a start that touches
a scene object. A start that is only inside the margin of an object (not touching it) plans with a warning, checked
without margin for that plan. A start that is only in self-collision plans anyway: those pairs are ignored for that plan. The
planner adds no ground: a scene without objects has none. `PLANNER_COLLISION=off` turns the checks off, for a
flow that is not adapted yet.

The adapter reads the core only through `arm_gate`: an adapter `inputs` entry from `planning_scene`, `planner`,
`ik_solver`, `trajectory_executor` or `app` is refused (timers, fragment outputs and the gate's `gate_status` are
fine). Known limit: a fragment node may read core outputs and re-emit them to an input the adapter declares; the
renderer and L0 do not follow data through a fragment. Fragments are package code and are trusted like the
adapter.

### Render a flow

```bash
dora-moveit-render --list --package PKG
```
```
package ref-arm-package (PKG), manifest 1.1
  arms:      ref_arm
  adapters:  ref_fake (ref_arm, fake, setpoint), ref_read (ref_arm, read), ref_sim (ref_arm, sim, setpoint)
  apps:      print_state
  fragments: -
  flows:     ref_fake (ref_fake + print_state), ref_read (ref_read + print_state, backbone none), ref_sim (ref_sim + print_state)
```

```bash
dora-moveit-render --package PKG --workspace WS --flow ref_sim
```
```
render id: <16 hex digits>  wrote WS/flows/ref_sim/ref_sim.gen.yml
```

This writes `WS/flows/ref_sim/ref_sim.gen.yml` and `render.json` next to it; run the dataflow with `dora run`
(it works from any directory: every node path is absolute). `--check` renders in memory and writes nothing:

```bash
dora-moveit-render --package PKG --workspace WS --check --flow ref_fake
```
```
render id: <16 hex digits>  flow: ref_fake  (checked, not written)
```

The same flow can be given field by field, which is the preset's own form: `--adapter ref_fake --app print_state
[--fragment NAME ...] [--planner simple|ompl] [--name NAME]`. Several `--package` options combine packages (for
example an arm and an application package). `--set NAME=VALUE` changes an app variable and is merged with the
preset's `set`; an undeclared variable is refused with the manifest file and key (exit 2) and leaves the previous
render untouched:

```
PKG/dora_moveit_package.yaml: provides.apps.print_state.vars: NOPE is not declared (has []); only declared variables can be set
```

What the generated file is like:

- **Line 1 is `# render id: <16 hex digits>`**, the hash of the dataflow and its record. Same inputs, same id.
  Quote it when you report a run. The generated files are not committed; regenerate them.
- **Nothing comes from the shell.** The renderer writes every environment variable a core node reads, with the
  executor's own defaults and the adapter's `tolerances` (only `arrival_tolerance`, `arrival_timeout_s`,
  `setpoint_expiry_s`, `start_limit_tolerance`: the ones the executor reads), the app's `vars` and the adapter's
  `env`, and `ROBOT_CONFIG_MODULE: ""` on a MoveGroup app. dora hands the shell's environment to every node; the
  explicit values override it. The one variable the renderer itself reads is `DORA_MOVEIT_CONTRACTS`: when set,
  it chooses the contracts directory packages are checked against and the core nodes are given (unset: the `contracts/`
  directory inside the installed `dora_moveit`); the compare tool and the conformance checks read it the same way. Rendering
  `ref_read` with `REF_ENABLE=1` exported still gives `REF_ENABLE: '0'` in the `arm` env. For the same reason, a
  shell variable with the name of an app variable no longer changes it: use `--set`, and a separate workspace
  if you want two variants side by side.
- **`pinned`**: a variable an adapter lists there must be in its `env`, or the render is refused. Use it for the
  switches that make hardware move (an enable, a bus selector), and for any variable that changes how the
  hardware is driven. L0 fails a `kind: read` adapter that pins nothing, and notes a `kind: real` one.
- **Checked before it is written**: the renderer runs L0's validity and safety wiring checks on the flow it
  builds and refuses one that fails (`flow <name>: nodes: ...`), so it never writes a flow L0 would fail on
  those.
- **Python nodes run with the interpreter that rendered**: core nodes as `-m dora_moveit.nodes.<id>`, and a
  `.py` file of the package as `path: <python>`, `args: <file>`, so the shell's `VIRTUAL_ENV` cannot choose a
  different Python.
- A package with a 1.0 manifest (no `provides.adapters`) is refused with "declares no adapter nodes".

A hand-written dataflow can be compared with a rendered one: `python -m dora_moveit.render.compare_cli HAND.yml
RENDERED.yml` prints one line per difference and exits 1 if there are any. More in
[`docs/RENDER.md`](RENDER.md).

### Check a package

```bash
dora-moveit-check check --package PKG --arm ref_arm --level 0|1|2 --workspace WS \
    [--work DIR] [--report FILE] [--set NAME=VALUE ...]
```

| Level | Needs | Proves |
|---|---|---|
| L0 | nothing running | the manifest, description, adapters, apps and every flow are valid; every flow renders (a package with no flow to render fails `static.render`); the arm's commands come only from `arm_gate` and the arm reads no other core node; the ports are registered; pinned variables are written, and every `read` adapter pins at least one |
| L1 | dora | the arm's `kind: fake` adapter keeps the arm controller contract (L1's checks `A1.*` to `A9.*`, and `E1.*` to `E4.*` when it declares a gripper) |
| L2 | dora, `mujoco`, `dora_mujoco` | the arm's `kind: sim` adapter, with the core backbone and MoveGroup, boots still, reaches its named poses, stops, latches estop, releases and shuts down cleanly |

All levels up to `--level` run, whatever the lower ones gave, so one run reports everything it can. The level
reached is the highest level whose checks all PASS with every level below it also PASS; a SKIP is not a pass.
Exit 0 means the requested level was reached. L0 on the reference package takes under a
second:

```bash
dora-moveit-check check --package PKG --arm ref_arm --level 0 --workspace WS
```
```
PASS static.manifest ref-arm-package (manifest 1.1, requires satisfied)
PASS static.description ref_arm 1.0, 1 chain(s); requires satisfied, named poses inside the limits
PASS static.adapters 3 adapter(s) of ref_arm: ref_fake (fake), ref_read (read), ref_sim (sim)
PASS static.apps 1 app(s)
PASS static.render 3 flow(s) rendered in memory and valid: ref_fake, ref_read, ref_sim
PASS static.safety_wiring 3 flow(s): the arm's commands come only from arm_gate
PASS static.ports 3 flow(s): every port the core backbone connects is registered and current
PASS static.safety_env 1 pinned variable(s) written with a value in 3 flow(s)
PASS static.core_untouched <core checkout> unchanged (git status)
level: L0
```

`--level 2` prints the same L0 lines, then `L1: ...` progress lines and the L1 checks, then the L2
checks (`L2.boot_still`, `L2.reach`, `L2.stop`, `L2.estop`, `L2.release`, `L2.shutdown`), and ends with
`level: L2`. On the reference package the whole run takes under a minute. A relaxed run says so:
`--level 1 --set arrival_tolerance=0.04` ends `L1: L1 PASS (overridden: arrival_tolerance=0.04)`. A failing
package prints `FAIL <id> <reason>` lines and `level: none` (or the last level it reached) and exits 1:

```bash
dora-moveit-check check --package PKG --arm nope --level 0 --workspace WS
```
```
PASS static.manifest ref-arm-package (manifest 1.1, requires satisfied)
FAIL static.description arm 'nope' is not provided by any package (have: ['ref_arm'])
FAIL static.adapters arm 'nope' declares no adapter of kind fake (L1 runs against it)
...
level: none
```

Things to know when reading a report:

- **`static.core_untouched` covers the whole run** (L0 through L2, including what dora writes) and is printed
  last. A run that leaves a file in the core checkout fails it.
- **Tolerances.** An adapter's `tolerances` go to the executor's environment only. The judges of L1 and L2 use the
  contract's defaults, and `--set NAME=VALUE`, which reaches both the executor and the judge. A package cannot
  loosen its own bar by declaring a tolerance; whoever runs the check does it, visibly (`overridden`).
- **No fake adapter, or no sim adapter** (or a sim in `trajectory` mode, which L2 does not drive): that level is
  SKIP with the reason, and the level is not reached.
- `report.json` is written to `WS/conformance/<arm>/` (`--work` changes it, `--report FILE` copies it): the
  checks, the render ids of the flows used, the overrides, the core and package commits. Attach it to the
  `verified` record. Its layout is in [`CONFORMANCE.md`](CONFORMANCE.md).
- L2 writes its flow to `WS/flows/l2_<arm>/`, driven by the core's own app so that every package is driven the
  same way; L1 and L2 logs are under the work directory.
- `python -m dora_moveit.conformance.selftest` shows that the checks catch bad packages and bad simulators (the
  reference package passes; each deliberately broken copy fails its target check).
