# Interface changes

## 2026-12-02 (A2)

- `arm_controller_contract` 1.0: first version (`docs/ARM_CONTROLLER_CONTRACT.md`). The end effector is not part of
  1.0; an optional `end_effector` port can follow as 1.1.
- `port_types` 2.0 (was 1.0): major, because `joint_state` and `robot_state` change from float32[] to JSON when the
  core switches to the contract (the encodings are changed in the commit that does it; this entry only moves the
  version). Added `arm_joint_state`, `arm_status`, `joint_setpoint`, `joint_trajectory`, `stop`, `estop`, `release`,
  `halt`, `gate_status`, `setpoint_out`, `trajectory_out`, `stop_request`, `estop_request`, `release_request`, `setpoint_in`, `trajectory_in` (the gate's input names for
  `setpoint_out`, `trajectory_out`). New
  optional key `deprecated` on an entry; `joint_commands`, `joint_positions`, `joint_state`, `robot_state` carry it.
  A package manifest that requires `port_types: ">=1.0,<2"` is rejected from now on.
- `port_types` 2.0, the encoding change the entry above announced: `joint_state` (IK seed) and `robot_state`
  (planning scene) are now `uint8[] json` in the `arm_joint_state` format, read by joint name against the arm
  description; dataflows wire the adapter's `arm_joint_state` to them. They are no longer `deprecated` (the core
  reads them). `joint_positions` has no core consumer any more (MoveGroup, DualMoveGroup and MotionCommander read
  `arm_joint_state`). No further version change: this is part of the 2.0 step.

## 2026-12-02

- `arm_description` 1.0, `package_manifest` 1.0, `port_types` 1.0: first versions.
