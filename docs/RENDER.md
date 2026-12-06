# dora-moveit-render: render a dataflow from robot packages

`dora-moveit-render` turns a package's manifest 1.1 declarations (`provides.adapters`, `apps`, `fragments`, `flows`; see
[`INTEGRATION.md`](INTEGRATION.md)) into a dora dataflow: the package's adapter node (`arm`) and
application (`app`), and the core's backbone behind the safety gate. It is a thin command line around
`dora_moveit.render.render` (the library, also used by the conformance checks).

```bash
# a preset from provides.flows
dora-moveit-render --package DIR [--package DIR ...] --workspace WS --flow NAME [--set NAME=VALUE ...]
# the same, field by field (the result is the same as the preset's)
dora-moveit-render --package DIR ... --workspace WS [--arm ARM] --adapter ADAPTER --app APP \
    [--fragment NAME ...] [--planner simple|ompl] [--name NAME] [--set NAME=VALUE ...]
dora-moveit-render ... --check           # render in memory only, write nothing
dora-moveit-render --list --package DIR  # arms, adapters, apps, fragments and flows of the packages
```

The old form, `python tools/render/render.py ...`, still works in a source checkout (it forwards to the same command inside the package).

Output, in `WS/flows/<name>/` (the core and package checkouts are only read):

- `<name>.gen.yml`: the dataflow. Line 1 is `# render id: <16 hex digits>`, then a do-not-edit note and the command
  that regenerates it. Every node path is absolute, so it runs from any directory.
- `render.json`: the record: render id, command, core commit (or version when it has none) and `commit_source` (`git` for a checkout, `direct_url` for the commit pip recorded for a git install, or null), each
  package's name, path, commit, manifest version and `requires`, the arm, adapter, app and fragments used, the
  `--set` values, planner, backbone, tolerances, the Python interpreter, and every node's env.

The render id is the first 16 hex digits of sha256 over the `.gen.yml` text without its first line, followed by
`render.json` without `render_id` serialized with `json.dumps(..., sort_keys=True)`. Same inputs, same id.

Both files are written to temporary files, fsynced, then renamed into place: a render that fails (for example
`--set` of an undeclared variable) or a write that fails leaves the previous result unchanged and no temporary
file behind.

Exit codes: 0 written (or checked, or listed); 2 package or argument error, one line `<file>: <field>: <reason>`
on stderr; 1 the files could not be written.

## What the renderer writes

- **Backbone** (`backbone: full`, the default): `arm_gate` (`ARM_GATE_MODE: local`), `planning_scene`, `planner`
  (`PLANNER_TYPE` from the preset's `planner` or `--planner`), `ik_solver`, `trajectory_executor`
  (`ARM_CONTROLLER_MODE` = the adapter's `mode`), each as `path: <python>`, `args: -m dora_moveit.nodes.<id>`
  with the interpreter that rendered. Wiring as in `docs/INTEGRATION.md` step 3: the executor's `setpoint_out`
  (`trajectory_out` in trajectory mode) goes to the gate, the gate's `joint_setpoint` (`joint_trajectory`),
  `stop`, `estop`, `release` go to `arm`. Timers: gate 50 ms, planning scene 1000 ms, executor 20 ms; the
  adapter's own tick is in its manifest `inputs`.
- **Gripper** (only when the adapter declares `end_effector` and the backbone is full; manifest 1.2): four wires,
  nothing else changes. `arm` gets the input `end_effector: arm_gate/end_effector`, and `arm_gate` the output
  `end_effector`. With a `move_group` app, `arm_gate` also gets the input `end_effector_in: app/end_effector_request`
  and the app the output `end_effector_request`. An app without `move_group` sends no gripper command. An adapter's
  own `inputs` may not name `end_effector` (a contract command port, like `estop`).
- **App**: with `uses: [move_group]` it gets MoveGroup's full port set (plan, IK and scene requests, the Cartesian path to the executor, the gate's
  stop / estop / release requests and their status inputs); without, it reads only `arm/arm_joint_state` and
  `arm/arm_status` and sends nothing to the core. Extra inputs (for example from a fragment) come from the
  manifest's `apps.<name>.inputs`.
- **`backbone: none`** (only with a `kind: read` adapter; the field-by-field form picks it for a read adapter):
  only `arm` and `app`, and no command input on `arm`.
- **Env, written out in full**: the adapter's `env`, the app's `env` and every `vars` entry (default or set value),
  and every variable a core node reads. `ROBOT_DESCRIPTION` (the arm description, absolute) goes on every core
  node, `arm` and `app`. Each core node also gets `DORA_MOVEIT_CONTRACTS` (the absolute contracts directory
  this core renders with). The nodes that call `load_config()` (planning scene, planner, IK, executor, and an
  app with `uses: [move_group]`, whose MoveGroup calls it too) get `ROBOT_CONFIG_MODULE: ""`, which counts as
  unset; such an app may not set it itself. An app with `uses: [move_group]` of a full-backbone flow whose adapter
  declares an `end_effector` also gets `DORA_MOVEIT_END_EFFECTOR: gripper` (written right after
  `ROBOT_CONFIG_MODULE`; the app may not set it); no other flow has it. The rest: `ARM_GATE_MODE: local`, `PLANNER_TYPE`,
  `IK_SOLVER_TYPE` (its default, `dls`), and on the executor `ARM_CONTROLLER_MODE`, `ARM_CONTROLLER_TIMING`,
  `EXEC_VELOCITY_SCALE`, `EXEC_ACCEL_SCALE` and all four tolerance variables. These take the executor's own
  defaults (`ExecutorConfig.from_env`; contract `DEFAULTS` for the tolerances) with the adapter's `tolerances`
  applied (`arrival_tolerance` → `ARRIVAL_TOLERANCE`, `arrival_timeout_s` → `ARRIVAL_TIMEOUT_S`,
  `setpoint_expiry_s` → `SETPOINT_EXPIRY_S`, `start_limit_tolerance` → `START_LIMIT_TOLERANCE`). Any other
  tolerance is refused, because the executor does not read it. Nothing written into a node comes from the
  environment of the shell that renders, with one exception: `DORA_MOVEIT_CONTRACTS`, when set, chooses the
  contracts directory the renderer loads packages and versions against and writes into the core nodes
  (`contracts_dir()`; the compare tool and the conformance checks read it the same way); unset, it is the `contracts/`
  directory inside the installed `dora_moveit`. Dora hands the shell's environment to every node, so the values written in the file
  are what override it (a read-only adapter's `ENABLE: "0"`, say). A variable an adapter lists in `pinned` must
  be in its `env`.
- **Known hand-off (A4):** `ARM_CONTROLLER_TIMING` is always written as `exact`. The manifest has no key in A3 for
  a trajectory-mode adapter whose controller does its own timing (`controller`). Such packages wait for A4.
- **Placeholders** in env values and args: `@PKG@` (root of the package the text comes from), `@WORKSPACE@`,
  `@FLOW_DIR@` (`WS/flows/<name>`), `@MODEL@` (the adapter's `model`), all expanded to absolute paths. Write a
  path into the package as `@PKG@/...`: a bare relative path in an adapter's or app's `env` or `args` is passed
  through as written, and the node resolves it against its working directory, which is the generated flow's
  directory (`WS/flows/<name>`), not the package.
- **Fragments** (`provides.fragments`, a YAML file with only `nodes:`) are merged by node id. Node paths are
  relative to the fragment file and must stay in the package (a bare name that is no file there, such as an
  executable on `PATH`, is kept as written). A fragment may not use a backbone id or `app`, may not output a
  contract command port name, and its outputs may not feed any input of the backbone or of `arm`, except an extra
  `arm` input the adapter declares in its manifest `inputs` (never a command port). Known limit: a fragment node
  may itself read core outputs (`planner/trajectory`, `app/...`) and re-emit them to such a declared `arm` input;
  the renderer and L0 do not follow data through a fragment. Fragments are package code, trusted like the
  adapter.

Refused, each with the manifest file and key: unknown or duplicate names across packages, a package without
`provides.adapters` (manifest 1.0), `--set` of an undeclared variable or a value outside its `values`, a package
setting `ROBOT_DESCRIPTION` (or a MoveGroup app setting `ROBOT_CONFIG_MODULE` or `DORA_MOVEIT_END_EFFECTOR`), an adapter `inputs` entry on a
contract command port, an adapter `inputs` entry from a core node other than `arm_gate` (`planning_scene`,
`planner`, `ik_solver`, `trajectory_executor`, `app`: the arm reads the core only through the gate; timers,
fragment outputs and the gate's other outputs such as `gate_status` are allowed), an app input clashing with the
core's wiring, a read adapter with the backbone or a non-read adapter without it, a MoveGroup app without the
backbone.

Before a flow is returned (and so before anything is written), the renderer runs the checks conformance L0 runs
on it (`dora_moveit.render.wiring`): every input comes from a node and output that exist, and the safety wiring
of `static.safety_wiring` holds (the arm's commands only from `arm_gate`, the arm reads no other core node,
only `arm` reads the gate's command outputs, only the gate reads the executor's setpoint / trajectory output, no
non-core node feeds a core node). A flow that fails is refused with `flow <name>: nodes: <problems>`.

Every Python node runs with the rendering interpreter: core nodes and `module:` adapters and apps as
`<python> -m <module>`; an adapter, app or fragment node whose path is a `.py` file as `path: <python>`,
`args: <absolute file> [args]`. Dora would otherwise choose the Python for a `.py` path itself, and its choice
depends on the shell, for example on `VIRTUAL_ENV`. Other executables stay as they are.

Tests: `dora_moveit/tests/render/` (the reference arm package, `--package builtin:ref_arm`, is the fixture). A package argument `builtin:<name>` names a package that ships inside `dora_moveit`; `ref_arm` is the only one.

## compare: is a hand-written flow the same as the rendered one?

```bash
python -m dora_moveit.render.compare_cli HAND.yml RENDERED.yml [--no-ignore-pinned-defaults]
```

`python tools/render/compare.py ...` still works too.

Nodes are matched by id; paths are resolved against each file's directory; a thin wrapper of a core node equals
`-m dora_moveit.nodes.<node>`; `path: X.py` equals `path: <python>, args: X.py`; inputs, outputs and env are
compared (`ROBOT_DESCRIPTION` by parsed content); order and comments are ignored. Each difference is one line,
`<node>: <field>: <hand value> != <rendered value>`. Variables only the renderer pins, at the value the core node
uses anyway, are listed as `pinned default:` and do not count; so is `ROBOT_CONFIG_MODULE: ""` on a rendered
MoveGroup `app` (one with every MoveGroup output). Exit 0 = no differences, 1 = differences, 2 = error.
