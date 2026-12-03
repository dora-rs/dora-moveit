# Integrating an arm with dora-moveit

An arm comes to dora-moveit as a **robot package**: a directory (usually its own repository) with a package
manifest, the arm's description and the hardware node that drives it. dora-moveit itself is not changed.

This document grows with the hardware-decoupling work. It covers the package manifest now; the arm controller
contract, conformance levels and the manipulation API are added as they land.

| Interface | Version | Defined in |
|---|---|---|
| Arm description | 1.0 | [`ARM_DESCRIPTION.md`](ARM_DESCRIPTION.md) |
| Package manifest | 1.0 | this document |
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

Unknown keys are errors, with the key named.

### What dora-moveit checks, in this order

1. The manifest exists and `manifest_version` is one dora-moveit reads.
2. Every `requires` entry is an interface dora-moveit has, at a version inside the range. Every unmet entry is
   reported as "the package needs X range, this dora-moveit has X version".
3. The manifest has only known keys. (After the version checks: a manifest for a newer dora-moveit may carry keys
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
