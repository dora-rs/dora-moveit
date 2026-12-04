# tools/render: render a dataflow from robot packages

`render.py` turns a package's manifest 1.1 declarations (`provides.adapters`, `apps`, `fragments`, `flows`; see
[`docs/INTEGRATION.md`](../../docs/INTEGRATION.md)) into a dora dataflow: the package's adapter node (`arm`) and
application (`app`), and the core's backbone behind the safety gate. It is a thin command line around
`dora_moveit.render.render` (the library, also used by the conformance checks).

```bash
# a preset from provides.flows
python tools/render/render.py --package DIR [--package DIR ...] --workspace WS --flow NAME [--set NAME=VALUE ...]
# the same, field by field (the result is the same as the preset's)
python tools/render/render.py --package DIR ... --workspace WS [--arm ARM] --adapter ADAPTER --app APP \
    [--fragment NAME ...] [--planner simple|ompl] [--name NAME] [--set NAME=VALUE ...]
python tools/render/render.py ... --check           # render in memory only, write nothing
python tools/render/render.py --list --package DIR  # arms, adapters, apps, fragments and flows of the packages
```

Output, in `WS/flows/<name>/` (the core and package checkouts are only read):

- `<name>.gen.yml`: the dataflow. Line 1 is `# render id: <16 hex digits>`, then a do-not-edit note and the command
  that regenerates it. Every node path is absolute, so it runs from any directory.
- `render.json`: the record: render id, command, core commit (or version when not run from a git checkout), each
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
- **App**: with `uses: [move_group]` it gets MoveGroup's full port set (plan, IK and scene requests, the gate's
  stop / estop / release requests and their status inputs); without, it reads only `arm/arm_joint_state` and
  `arm/arm_status` and sends nothing to the core. Extra inputs (for example from a fragment) come from the
  manifest's `apps.<name>.inputs`.
- **`backbone: none`** (only with a `kind: read` adapter; the field-by-field form picks it for a read adapter):
  only `arm` and `app`, and no command input on `arm`.
- **Env, written out in full**: the adapter's `env`, the app's `env` and every `vars` entry (default or set value),
  the core variables above, `ROBOT_DESCRIPTION` (the arm description, absolute) on every core node, `arm` and
  `app`, and the adapter's `tolerances` as executor variables (`arrival_tolerance` → `ARRIVAL_TOLERANCE`,
  `arrival_timeout_s` → `ARRIVAL_TIMEOUT_S`, `setpoint_expiry_s` → `SETPOINT_EXPIRY_S`, `start_limit_tolerance`
  → `START_LIMIT_TOLERANCE`; any other tolerance is refused, the executor does not read it). Nothing comes from
  the environment of the shell that renders; since dora hands that environment to every node, the values in
  the file are what override it (a read-only adapter's `ENABLE: "0"`, say).
- **Placeholders** in env values and args: `@PKG@` (root of the package the text comes from), `@WORKSPACE@`,
  `@FLOW_DIR@` (`WS/flows/<name>`), `@MODEL@` (the adapter's `model`), all expanded to absolute paths.
- **Fragments** (`provides.fragments`, a YAML file with only `nodes:`) are merged by node id. Node paths are
  relative to the fragment file and must stay in the package (a bare name that is no file there, such as an
  executable on `PATH`, is kept as written). A fragment may not use a backbone id or `app`, may not output a
  contract command port name, and its outputs may not feed any input of the backbone or of `arm`, except an extra
  `arm` input the adapter declares in its manifest `inputs` (never a command port).

Refused, each with the manifest file and key: unknown or duplicate names across packages, a package without
`provides.adapters` (manifest 1.0), `--set` of an undeclared variable or a value outside its `values`, a package
setting `ROBOT_DESCRIPTION`, an adapter `inputs` entry on a contract command port, an app input clashing with
the core's wiring, a read adapter with the backbone or a non-read adapter without it, a MoveGroup app without
the backbone.

Package nodes given as a `path` to a `.py` file are started by dora with its own choice of Python (with an
activated virtual environment, `VIRTUAL_ENV`, that environment's); adapters and apps given as `module` run with
the rendering interpreter, like the core nodes.

Tests: `dora_moveit/tests/render/` (the reference arm package `tools/conformance/ref_arm_package` is the fixture).
