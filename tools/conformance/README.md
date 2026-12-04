# Arm package conformance

`run.py check` proves that an arm package fits the core, in levels. Each level builds on the one before; a SKIP
stops the level exactly as a FAIL does.

```
python tools/conformance/run.py check --package DIR [--package DIR ...] --arm ARM --level 0|1|2 \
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
| `static.render` | every manifest flow, plus the arm's fake and sim adapters, renders in memory into a valid dataflow (sources and outputs exist, ids unique) |
| `static.safety_wiring` | in every rendered flow: the arm's command inputs come only from `arm_gate`; only the gate reads the executor's setpoint/trajectory; no non-core node feeds a core node; no command port in a `backbone: none` flow (`check_safety_wiring(dataflow)`) |
| `static.ports` | every port the core backbone connects is in `contracts/port_types.yaml` and not deprecated |
| `static.safety_env` | each variable an adapter lists in `pinned` is written, with a value, in the rendered `arm` env (`check_safety_env`) |
| `static.core_untouched` | the core checkout is unchanged by the run: `git status --porcelain --untracked-files=all` before and after (file mtimes when it is not a git checkout) |

## L1 and L2

L1 (adapter against the contract, fake arm) is `arm_l1/`, see `arm_l1/README.md`; its report goes verbatim under
`levels.L1`. L2 (MuJoCo chain) comes with the next step. Until then `--level 1` and `--level 2` are refused.

## Report

`report.json`: `tool, core_commit, packages[{name, path, commit}], arm, requested_level, level,
levels{L0{checks}, L1, L2}, renders{flow: render id}, overrides, work, workspace` (`commit` is null for a package
that is not a git checkout; a level that was not run is null).

## Test fixtures

`ref_arm_package/` is a made-up arm packaged as a real one is; every check passes on it.
`tests/fixtures/bad_packages/<name>/` are copies of it with one change each, one target check per copy.
