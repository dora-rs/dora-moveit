# Arm description

**Interface version: `arm_description` 1.0** (`contracts/versions.yaml`; rules in `contracts/README.md`).

An arm description is a YAML file (`<name>.arm.yaml`) holding the physical quantities of an arm: its joints and
limits, the transforms between links, collision geometry, named poses, where the arm is mounted and where its
tool point is. The core reads it with `dora_moveit.description.arm.load_arm_description`. Nothing else about
the robot lives in the core.

Units: metres, radians, rad/s, rad/s², N·m. Angles of `rpy` are roll, pitch, yaw in radians.

## Example

```yaml
format: arm_description
version: "1.0"
name: ref_arm                      # lower case, digits, underscores
collision_margin: 0.015            # m, added around every collision sphere
chains:
  main:                            # one chain for a single arm; two for a dual arm (the names become ARM_CHAINS)
    mount: {parent: world, xyz: [0, 0, 0], rpy: [0, 0, 0]}   # chain base in the world (zero for a single chain)
    joints:                        # in joint order
      - {name: joint1, type: revolute, lower: -3.0, upper: 3.0, velocity: 3.14,
         effort: 20.0, acceleration: 5.0, origin: {xyz: [0, 0, 0.2], rpy: [0, 0, 0]}}
    collision:                     # in link order: base, then the link after each joint (1 to joints + 1 entries)
      - {link: base, shape: sphere, size: [0.05]}
      - {link: link1, shape: sphere, size: [0.04]}
    tool: {xyz: [0, 0, 0.1]}       # optional: tool point in the last link's frame
    named_poses:                   # `home` is required; `safe` defaults to `home`
      home: [0.0]
```

## Fields

| Key | Required | Meaning |
|---|---|---|
| `format` | yes | Always `arm_description` |
| `version` | yes | `MAJOR.MINOR` of this format the file is written for. The major must equal the core's; the minor must not be newer |
| `name` | yes | Name of the arm |
| `collision_margin` | yes | Safety margin around collision geometry, m |
| `chains` | yes | Mapping of chain name to chain. Every chain must have the same number of joints, the same joint limits (`lower`, `upper`, `velocity`, `effort`, `acceleration`) and the same `tool`: the core applies the first chain's to all of them |
| `chains.<c>.mount` | yes | `parent` (`world` in 1.0), `xyz`, `rpy` of the chain base. A single chain sits at the world origin: its `xyz` and `rpy` must be zero |
| `chains.<c>.joints[]` | yes | `name` (unique), `type` (`revolute` in 1.0: the core models every joint as revolute), `lower` ≤ `upper`, `velocity` > 0; optional `effort` > 0, `acceleration` > 0, `axis` (3 numbers, not all zero; the joint's axis in its own frame, local Z when absent); `origin` `{xyz, rpy}`: the joint frame relative to the previous link |
| `chains.<c>.collision[]` | yes | 1 to joints + 1 entries, in link order: entry 0 is on the base, entry i on the link after joint i. Links past the list have **no** collision geometry. Each entry: `link` (`base` for entry 0, `link<i>` for entry i: the name must match the position), `shape` (`sphere` in 1.0), `size` (`[radius]`, > 0) |
| `chains.<c>.tool` | no | `xyz` of the tool point in the last link's frame |
| `chains.<c>.named_poses` | yes | Pose name to joint values. `home` required; every value within its joint's limits; `safe` defaults to `home` |

## Checks

The loader first checks `version`: a file written for a newer format gets the version error, not an error about a
key this core does not know yet. It then rejects, naming the file and the key's path: unknown keys, missing keys,
wrong types, a joint type other than `revolute`, `lower` above `upper`, duplicate joint names, an empty collision list
or one longer than joints + 1, a collision `link` that does not match its position, a named pose of the wrong length or
outside the limits, chains that differ in joint count, joint limits or tool, a `mount.parent` other than `world`, and a
single chain with a non-zero mount. Every field the loader accepts takes effect in the core.

## What is not in a description

The layout of a simulation model (where the arm's joints sit in MuJoCo's `qpos`, how many actuators the model
has) is not a property of the arm. It belongs to the simulation adapter, not to the description.

## Using a description

`load_config()` reads a description when `ROBOT_DESCRIPTION` names its file (and `ROBOT_CONFIG_MODULE` is not
set); the result satisfies the `RobotConfig` protocol the operators use.

**Limitation until the simulation adapter carries its own layout:** a config built from a description has no
simulation layout fields, so the operators use their defaults: the arm's joints start at `qpos[0]` and the model has
exactly one actuator per joint (per chain for a dual arm). That holds for a hardware node that publishes only the arm's
joints, and for MuJoCo models laid out that way. It does **not** hold for the in-tree MuJoCo examples whose config
class sets `ARM_QPOS_START`, `NUM_ACTUATORS` or `ARM_ACTUATOR_START` (for example SO-101 and reBot, whose
pick-and-place scenes put the object's free joint first, and the dual GEN72): run those with `ROBOT_CONFIG_MODULE`. Nothing detects the mismatch; the arm would read and command the
wrong joints.
