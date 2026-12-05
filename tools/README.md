# tools/

Scripts in a source checkout. The ones below only forward to the same code inside the installed `dora_moveit`
package, so the old commands keep working; the package command is the preferred form.

| Script | Package entry |
| --- | --- |
| `render/render.py` | `dora-moveit-render` (`dora_moveit.render.cli`) |
| `render/compare.py` | `python -m dora_moveit.render.compare_cli` |
| `description/from_config.py` | `python -m dora_moveit.description.tools.from_config` |
| `description/to_mjcf.py` | `python -m dora_moveit.description.tools.to_mjcf` |
| `conformance/run.py` | `dora-moveit-check` (`dora_moveit.conformance.cli`) |
| `conformance/selftest.py` | `python -m dora_moveit.conformance.selftest` (needs a source checkout) |
| `conformance/arm_l1/run.py` | `python -m dora_moveit.conformance.arm_l1.run` |
| `conformance/arm_l1/selftest.py` | `python -m dora_moveit.conformance.arm_l1.selftest` (needs a source checkout) |

A script uses the installed package when there is one, and otherwise the checkout's `dora_moveit/` directory.
Relative paths in the arguments are resolved against the directory you run it from.

See [`docs/RENDER.md`](../docs/RENDER.md) for the renderer and [`docs/CONFORMANCE.md`](../docs/CONFORMANCE.md) for the conformance checks.
