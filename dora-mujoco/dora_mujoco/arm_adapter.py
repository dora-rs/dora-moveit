"""dora-mujoco as a setpoint-mode adapter of the arm controller contract 1.2, without a gripper
(docs/ARM_CONTROLLER_CONTRACT.md).

The arm's joints are found in the MuJoCo model by the arm description's names (``JointMap``); each needs a position
actuator. ``SetpointAdapterCore`` decides what to do; ``MujocoArmAdapter`` carries it out in the simulation and
measures; ``ContractNode`` is the dora side (ports, status cadence, truth log). ``main.py`` turns this on only when
``ROBOT_DESCRIPTION`` is set.

How the core's commands are carried out:

- ``track``: the actuators' ``ctrl`` follows the setpoint through a drive profile (``_Drive``) that keeps to the
  description's velocity and acceleration of each joint (no acceleration in the description: full speed in 0.5 s,
  as D4), like a servo drive's limits: a smooth stream of setpoints within the limits is followed closely (the
  setpoints' velocity is fed forward), a step is not passed on as a jump. Without the profile a MuJoCo position
  servo given a 1.2 rad step reaches twice the description's velocity.
- ``hold`` and ``estop``: brake, then hold where the arm came to rest. While braking the servo adds no force:
  ``ctrl`` follows the measured position every physics step (no spring force) and the arm actuators' velocity gain
  (``kv``) is set to zero; the arm joints' damping is raised so that each stops with a time constant of about
  ``BRAKE_TAU_S``. Once every arm joint is slower than ``BRAKE_REST_VELOCITY`` (or after ``BRAKE_MAX_S``), damping
  and ``kv`` are put back and ``ctrl`` stays at that position. Holding the position measured when the hold began
  would make a moving arm overshoot and come back, and it would still move after its stop was confirmed.
  Why ``kv`` is off: with ``ctrl`` at the measured position the servo's force is ``-kv * qvel``, which on a stiff
  servo (e.g. a wrist joint: kv 250 against a 20 N*m force limit) is clamped to the force limit. MuJoCo integrates a
  clamped force explicitly (no velocity derivative), and on a light joint (inertia far below ``timestep * kv``) it
  turns the velocity around every physics step: a cycle of a few rad/s that outlasts the brake and the hold. The
  joint damping is never clamped and always integrated implicitly.
- The core judges "still" (stop and estop ``confirmed``) by the larger of the measured velocity and the mean speed
  over the last tick, so a decelerating arm is not reported still while it covered more than ``stop_velocity``
  per second in the last control period.
- Gravity (and the other bias forces) of the arm's joints is compensated every physics step, as a real arm's
  servo does; without it a position servo sags, so the arm would move at start and drift after a stop.
- ``fit_damping``: dora-mujoco gives every hinge a damping of 10 N*m*s/rad, which keeps a joint with a small force
  limit far below its description velocity (5 N*m / 10 = 0.5 rad/s against 3.9 rad/s). The arm joints' damping is
  lowered to ``DAMPING_SHARE`` x force limit / description velocity, so the damping takes at most that share of
  the force at full speed.
- The physics runs in real time: every ``tick`` advances the simulation by the wall time since the previous tick
  (at most ``MAX_STEP_S``), because the contract's times (setpoint expiry, stop confirmation) are wall time.
"""

from __future__ import annotations

import dataclasses
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, Mapping, Optional, Tuple

import mujoco
import numpy as np
import yaml

from dora_moveit.controller.adapter_core import AdapterCommand, SetpointAdapterCore
from dora_moveit.controller.messages import (
    CONTRACT_VERSION,
    DEFAULTS,
    ArmStatus,
    ChainState,
    ContractDefaults,
    ContractError,
    JointState,
    chain_spec,
    decode_estop,
    decode_request,
    decode_setpoint,
    encode,
)
from dora_moveit.controller.source_stamps import SourceStamper
from dora_moveit.controller.truth import TruthLog
from dora_moveit.description.arm import ArmDescription, load_arm_description

BRAKE_TAU_S = 0.005          # s: time constant of the brake (damping = joint inertia / BRAKE_TAU_S)
BRAKE_REST_VELOCITY = 0.005  # rad/s: below this on every arm joint the brake ends and the hold position is fixed
BRAKE_MAX_S = 0.5            # simulated seconds: the hold position is fixed after this even if not yet at rest
DAMPING_SHARE = 0.5          # fit_damping: share of a joint's force limit its damping takes at full speed
FULL_SPEED_S = 0.5           # a joint without an acceleration in the description reaches full speed in this time
SETPOINT_STALE_S = 0.06      # the setpoints' velocity is taken as zero when they have not changed for this long
MAX_STEP_S = 0.05            # a late tick advances the simulation by at most this (it falls behind, never jumps)
STATUS_PERIOD_S = 0.1        # well inside the contract's status_max_interval_s

_MOVING_JOINTS = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
_JOINT_TRANSMISSION = int(mujoco.mjtTrn.mjTRN_JOINT)

Positions = Dict[str, np.ndarray]


# ---------------------------------------------------------------- joint names

def _model_joint_names(model) -> list:
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"<unnamed {j}>" for j in range(model.njnt)]


def _is_position_actuator(model, a: int) -> bool:
    kp = model.actuator_gainprm[a, 0]
    return (int(model.actuator_trntype[a]) == _JOINT_TRANSMISSION
            and int(model.actuator_gaintype[a]) == int(mujoco.mjtGain.mjGAIN_FIXED)
            and int(model.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
            and kp > 0 and abs(model.actuator_biasprm[a, 1] + kp) <= 1e-9 * max(1.0, kp))


def _read_map(path: Path, desc: ArmDescription) -> Dict[str, Dict[str, str]]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    chains = {c.name: {j.name for j in c.joints} for c in desc.chains}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a joint map is {{<chain>: {{<description joint>: <MuJoCo joint>}}}}")
    out: Dict[str, Dict[str, str]] = {}
    for cname, joints in data.items():
        if cname not in chains:
            raise ValueError(f"{path}: chain {cname!r} is not in the arm description (chains: {sorted(chains)})")
        if not isinstance(joints, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                                    for k, v in joints.items()):
            raise ValueError(f"{path}: chain {cname!r}: expected {{<description joint>: <MuJoCo joint>}}")
        unknown = sorted(set(joints) - chains[cname])
        if unknown:
            raise ValueError(f"{path}: chain {cname!r}: joints {unknown} are not in the arm description "
                             f"(joints: {sorted(chains[cname])})")
        out[cname] = dict(joints)
    return out


@dataclasses.dataclass
class JointMap:
    """Where the description's joints are in the MuJoCo model; per chain, in the description's joint order."""

    spec: Dict[str, Tuple[str, ...]]
    mujoco_names: Dict[str, Tuple[str, ...]]
    qpos_index: Dict[str, np.ndarray]
    qvel_index: Dict[str, np.ndarray]
    ctrl_index: Dict[str, np.ndarray]

    @classmethod
    def load(cls, model, desc: ArmDescription, map_path: Optional[Path]) -> "JointMap":
        """Find every description joint in ``model``: by the name in the map file (YAML ``{<chain>: {<description
        joint>: <MuJoCo joint>}}``), else by its own name. ``ValueError`` when a joint is not in the model (the
        message lists the model's joints) or has no position actuator."""
        mapping = _read_map(map_path, desc) if map_path is not None else {}
        spec = chain_spec(desc)
        names, qpos, qvel, ctrl = {}, {}, {}, {}
        used: Dict[int, str] = {}
        for c in desc.chains:
            mj_names, qi, vi, ci = [], [], [], []
            for j in c.joints:
                mj = mapping.get(c.name, {}).get(j.name, j.name)
                where = f"chain {c.name!r} joint {j.name!r}" + (f" (MuJoCo joint {mj!r})" if mj != j.name else "")
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, mj)
                if jid < 0:
                    raise ValueError(f"{where}: no joint {mj!r} in the MuJoCo model; give ARM_JOINT_MAP a map file "
                                     f"(model joints: {_model_joint_names(model)})")
                if int(model.jnt_type[jid]) not in _MOVING_JOINTS:
                    raise ValueError(f"{where}: MuJoCo joint {mj!r} is not a hinge or slide joint")
                if jid in used:
                    raise ValueError(f"{where}: MuJoCo joint {mj!r} is already used for {used[jid]}")
                used[jid] = where
                acts = [a for a in range(model.nu) if int(model.actuator_trntype[a]) == _JOINT_TRANSMISSION
                        and model.actuator_trnid[a, 0] == jid]
                pos = [a for a in acts if _is_position_actuator(model, a)]
                if not pos:
                    on_it = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or a for a in acts]
                    raise ValueError(f"{where}: MuJoCo joint {mj!r} has no position actuator "
                                     f"(actuators on it: {on_it})")
                mj_names.append(mj)
                qi.append(model.jnt_qposadr[jid])
                vi.append(model.jnt_dofadr[jid])
                ci.append(pos[0])
            names[c.name] = tuple(mj_names)
            qpos[c.name] = np.array(qi, dtype=int)
            qvel[c.name] = np.array(vi, dtype=int)
            ctrl[c.name] = np.array(ci, dtype=int)
        return cls(spec, names, qpos, qvel, ctrl)


def _clip_ctrl(model, idx: np.ndarray, values: np.ndarray) -> np.ndarray:
    lo, hi = model.actuator_ctrlrange[idx, 0], model.actuator_ctrlrange[idx, 1]
    limited = model.actuator_ctrllimited[idx].astype(bool) & (lo < hi)
    return np.where(limited, np.clip(values, lo, hi), values)


def set_initial_pose(model, data, joint_map: JointMap, desc: ArmDescription, pose: str) -> None:
    """Put the arm in the description's named pose: ``qpos`` and the actuators' ``ctrl``, velocity zero."""
    for c in desc.chains:
        if pose not in c.named_poses:
            raise ValueError(f"SIM_INITIAL_POSE={pose!r}: chain {c.name!r} has no such named pose "
                             f"({sorted(c.named_poses)})")
    for c in desc.chains:
        q = np.array(c.named_poses[pose], dtype=float)
        data.qpos[joint_map.qpos_index[c.name]] = q
        data.qvel[joint_map.qvel_index[c.name]] = 0.0
        data.ctrl[joint_map.ctrl_index[c.name]] = _clip_ctrl(model, joint_map.ctrl_index[c.name], q)
    mujoco.mj_forward(model, data)


def _force_limit(model, dof: int, act: int) -> Optional[float]:
    """The smaller of the joint's ``actuatorfrcrange`` and the actuator's ``forcerange``; ``None``: unlimited."""
    jnt = int(model.dof_jntid[dof])
    limits = []
    if model.jnt_actfrclimited[jnt]:
        limits.append(float(np.max(np.abs(model.jnt_actfrcrange[jnt]))))
    if model.actuator_forcelimited[act]:
        limits.append(float(np.max(np.abs(model.actuator_forcerange[act]))))
    return min(limits) if limits else None


def fit_damping(model, joint_map: JointMap, desc: ArmDescription) -> Dict[str, np.ndarray]:
    """Lower the arm joints' damping to ``DAMPING_SHARE`` x force limit / description velocity where that is less
    than what the model has (see the module doc). Returns the damping per chain."""
    out = {}
    for c in desc.chains:
        dofs, acts = joint_map.qvel_index[c.name], joint_map.ctrl_index[c.name]
        for j, dof, act in zip(c.joints, dofs, acts):
            f = _force_limit(model, int(dof), int(act))
            if f is not None and j.velocity > 0:
                model.dof_damping[dof] = min(float(model.dof_damping[dof]), DAMPING_SHARE * f / j.velocity)
        out[c.name] = model.dof_damping[dofs].copy()
    return out


def _mass_diagonal(model, data) -> np.ndarray:
    """Diagonal of the joint-space inertia matrix at the last ``mj_forward``."""
    full = np.zeros((model.nv, model.nv))
    try:
        mujoco.mj_fullM(model, data, full)  # MuJoCo 4
    except TypeError:
        mujoco.mj_fullM(model, full, data.qM)  # MuJoCo 3
    return np.diag(full).copy()


def make_core(desc: ArmDescription, defaults: ContractDefaults = DEFAULTS) -> SetpointAdapterCore:
    lower = {c.name: np.array([j.lower for j in c.joints]) for c in desc.chains}
    upper = {c.name: np.array([j.upper for j in c.joints]) for c in desc.chains}
    return SetpointAdapterCore(chain_spec(desc), lower, upper, defaults)


# ---------------------------------------------------------------- the arm in the simulation

class _Drive:
    """Reference position ``r`` of one chain's joints, moved toward a setpoint ``s`` (velocity ``s_dot``) with
    speed at most ``v_max`` and acceleration at most ``a_max``: feed-forward of ``s_dot`` plus the fastest approach
    that can still stop at ``s``."""

    def __init__(self, r: np.ndarray, v_max: np.ndarray, a_max: np.ndarray):
        self.v_max, self.a_max = np.asarray(v_max, dtype=float), np.asarray(a_max, dtype=float)
        self.reset(r)

    def reset(self, r: np.ndarray) -> None:
        self.r = np.array(r, dtype=float)
        self.w = np.zeros_like(self.r)

    def step(self, s: np.ndarray, s_dot: np.ndarray, h: float) -> np.ndarray:
        e = s - self.r
        approach = np.sign(e) * np.minimum(np.sqrt(2.0 * self.a_max * np.abs(e)), np.abs(e) / h)
        w_des = np.clip(s_dot + approach, -self.v_max, self.v_max)
        self.w = self.w + np.clip(w_des - self.w, -self.a_max * h, self.a_max * h)
        self.r = self.r + self.w * h
        return self.r


class MujocoArmAdapter:
    """Carries out ``core``'s commands on the simulated arm and measures it (see the module docstring).

    ``sim`` has ``model`` and ``data`` (``MuJoCoSimulator``). On construction the arm's actuators are set to the
    arm's current position, so the arm stays where it is until the first setpoint. With ``desc`` setpoints go
    through the drive profile with the description's limits; without it ``ctrl`` is the setpoint itself.
    """

    def __init__(self, sim, joint_map: JointMap, core: SetpointAdapterCore,
                 wall: Callable[[], float] = time.time, desc: Optional[ArmDescription] = None,
                 mono_ns: Callable[[], int] = time.monotonic_ns):
        self.sim, self.model, self.data = sim, sim.model, sim.data
        # CLOCK_MONOTONIC ns; ``read_ns`` is when the newest measurement was read (the construction time, until a
        # first ``state()``)
        self.mono_ns = mono_ns
        self.read_ns = mono_ns()
        self.map, self.core, self.wall = joint_map, core, wall
        self._dofs = np.concatenate([joint_map.qvel_index[c] for c in joint_map.spec])
        self._damping = self.model.dof_damping[self._dofs].copy()  # the arm joints' damping outside a brake
        self._acts = np.concatenate([joint_map.ctrl_index[c] for c in joint_map.spec])
        self._kv = self.model.actuator_biasprm[self._acts, 2].copy()  # -kv of the arm's servos outside a brake
        # raising damping is stable only where MuJoCo integrates it implicitly (not RK4)
        self._can_brake = int(self.model.opt.integrator) != int(mujoco.mjtIntegrator.mjINT_RK4)
        for c in joint_map.spec:
            ci = joint_map.ctrl_index[c]
            self.data.ctrl[ci] = _clip_ctrl(self.model, ci, self.data.qpos[joint_map.qpos_index[c]])
        self._last_tick: Optional[float] = None
        self._debt = 0.0  # simulated time owed to the wall clock, less than one timestep
        self._hold_key: Optional[tuple] = None  # the core's current hold or estop, to notice a new one
        self._rest: Optional[Positions] = None  # where the arm came to rest in it (None: braking)
        self._brake_t0 = 0.0
        self._prev: Optional[Tuple[float, Positions]] = None  # (sim time, positions) at the previous measurement
        self._drives: Optional[Dict[str, _Drive]] = None
        if desc is not None:
            q, _ = self.measure()
            self._drives = {}
            for c in desc.chains:
                v = np.array([j.velocity for j in c.joints])
                a = np.array([j.acceleration if j.acceleration else j.velocity / FULL_SPEED_S for j in c.joints])
                self._drives[c.name] = _Drive(q[c.name], v, a)
        self._target: Optional[Positions] = None  # the setpoint being tracked (None: not tracking)
        self._target_t = 0.0  # when it last changed
        self._target_dot: Positions = {}  # its velocity, estimated from its changes

    # ------------------------------------------------------------ measuring

    def measure(self) -> Tuple[Positions, Positions]:
        q = {c: self.data.qpos[i].copy() for c, i in self.map.qpos_index.items()}
        v = {c: self.data.qvel[i].copy() for c, i in self.map.qvel_index.items()}
        return q, v

    def state(self, now: float) -> JointState:
        """The measured state, also fed to the core. Velocity is MuJoCo's ``qvel``: measured, never 0 by default.

        The core gets, for its stillness test, the larger of ``qvel`` and the mean speed since the previous
        measurement."""
        q, v = self.measure()
        self.read_ns = self.mono_ns()  # right where the positions were copied out of the MuJoCo data
        t = float(self.data.time)
        v_still = v
        if self._prev is not None and t > self._prev[0]:
            dt = t - self._prev[0]
            v_still = {c: np.maximum(np.abs(v[c]), np.abs(q[c] - self._prev[1][c]) / dt) for c in q}
        self._prev = (t, q)
        self.core.on_state(q, v_still, now)
        return JointState(self.wall(), {
            c: ChainState(names, tuple(float(x) for x in q[c]), tuple(float(x) for x in v[c]))
            for c, names in self.map.spec.items()})

    def status(self, now: float) -> ArmStatus:
        return self.core.status(now, mode="setpoint", enabled=True)

    # ------------------------------------------------------------ commanding

    def _write_ctrl(self, target: Positions) -> None:
        for c, ci in self.map.ctrl_index.items():
            self.data.ctrl[ci] = _clip_ctrl(self.model, ci, np.asarray(target[c], dtype=float))

    def apply(self, now: float) -> AdapterCommand:
        """Write ``core.command(now)`` into ``data.ctrl`` (a hold or estop starts braking; see the module doc)."""
        cmd = self.core.command(now)
        if cmd.target is None:  # nothing measured yet: send nothing
            return cmd
        if cmd.kind == "track":
            if self._hold_key is not None and self._rest is None:
                self._end_brake()
            self._hold_key, self._rest = None, None
            self._track(cmd.target, now)
            return cmd
        self._target = None
        key = (cmd.kind,) + tuple(float(x) for c in sorted(cmd.target) for x in cmd.target[c])
        if key != self._hold_key:
            self._hold_key, self._rest, self._brake_t0 = key, None, float(self.data.time)
            self._start_brake()
        if self._rest is not None:
            self._write_ctrl(self._rest)
        return cmd

    def _track(self, target: Positions, now: float) -> None:
        if self._drives is None:
            self._write_ctrl(target)
            return
        if self._target is None:  # tracking starts: from where the arm is, at rest, no setpoint velocity yet
            q, _ = self.measure()
            for c, drive in self._drives.items():
                drive.reset(q[c])
            self._target_dot = {c: np.zeros_like(q[c]) for c in q}
        elif any(np.any(target[c] != self._target[c]) for c in target):
            dt = max(now - self._target_t, 1e-3)
            for c, drive in self._drives.items():
                raw = np.clip((target[c] - self._target[c]) / dt, -drive.v_max, drive.v_max)
                self._target_dot[c] = 0.5 * self._target_dot[c] + 0.5 * raw
        else:  # the same setpoint again
            if now - self._target_t > SETPOINT_STALE_S:
                self._target_dot = {c: np.zeros_like(v) for c, v in self._target_dot.items()}
            return
        self._target = {c: np.array(v, dtype=float) for c, v in target.items()}
        self._target_t = now

    def _start_brake(self) -> None:
        if self._can_brake:
            inertia = _mass_diagonal(self.model, self.data)[self._dofs]
            self.model.dof_damping[self._dofs] = np.maximum(self._damping, inertia / BRAKE_TAU_S)
            self.model.actuator_biasprm[self._acts, 2] = 0.0  # the servo adds no damping force (module doc)

    def _end_brake(self) -> None:
        self.model.dof_damping[self._dofs] = self._damping
        self.model.actuator_biasprm[self._acts, 2] = self._kv

    def physics_step(self, step_fn: Optional[Callable[[], None]] = None) -> None:
        """One physics step with the arm's bias forces compensated and the brake carried out."""
        d = self.data
        d.qfrc_applied[self._dofs] = d.qfrc_bias[self._dofs]
        if self._hold_key is not None and self._rest is None:
            q, _ = self.measure()
            if (np.max(np.abs(d.qvel[self._dofs])) < BRAKE_REST_VELOCITY
                    or d.time - self._brake_t0 >= BRAKE_MAX_S):
                self._rest = q
                self._end_brake()
            self._write_ctrl(q)
        elif self._target is not None and self._drives is not None:
            h = float(self.model.opt.timestep)
            self._write_ctrl({c: drive.step(self._target[c], self._target_dot[c], h)
                              for c, drive in self._drives.items()})
        if step_fn is None:
            mujoco.mj_step(self.model, d)
        else:
            step_fn()

    def tick(self, now: float, step_fn: Optional[Callable[[], None]] = None) -> JointState:
        """One control cycle: command, advance the simulation by the wall time since the last tick, measure."""
        dt = 0.0 if self._last_tick is None else min(max(now - self._last_tick, 0.0), MAX_STEP_S)
        self._last_tick = now
        self._debt += dt
        ts = float(self.model.opt.timestep)
        n = int(self._debt / ts + 1e-6)
        self._debt = max(self._debt - n * ts, 0.0)
        self.apply(now)
        for _ in range(n):
            self.physics_step(step_fn)
        return self.state(now)


# ---------------------------------------------------------------- dora ports

class ContractNode:
    """The contract's ports on a ``MujocoArmAdapter``: one dora event at a time, outputs through ``out``.

    Inputs: ``tick`` (the control cycle: step and send ``arm_joint_state``), ``joint_setpoint``, ``stop``,
    ``estop``, ``release``; ``control_input`` is ignored with one warning. Other inputs are left to the caller.
    ``arm_status`` is sent after any event that changes it, else every ``STATUS_PERIOD_S``.
    """

    def __init__(self, adapter: MujocoArmAdapter, out: Callable, truth: TruthLog,
                 clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time,
                 step_fn: Optional[Callable[[], None]] = None):
        self.adapter, self.core, self.truth = adapter, adapter.core, truth
        # outputs go through a literal send_output("...") so the port names can be found in the code
        self.node = SimpleNamespace(send_output=out)
        self.clock, self.wall, self.step_fn = clock, wall, step_fn
        self.control_input_warnings = 0  # warnings printed: one
        self.last_status: Optional[ArmStatus] = None
        self.last_status_t = -math.inf
        # contract 1.2: one stamper per process; stamps are taken only for a message that is sent
        self.stamper = SourceStamper(mono_ns=adapter.mono_ns)

    def handle(self, event: dict) -> bool:
        """One dora event; ``False`` when the node should end."""
        now = self.clock()
        kind = event["type"]
        if kind == "INPUT":
            port, value = event["id"], event.get("value")
            if port == "tick":
                self.on_tick(now)
            elif port == "joint_setpoint":
                try:
                    sp = decode_setpoint(value)
                except ContractError as exc:
                    self.core.refuse("not_finite" if "finite" in str(exc) else "format", now)
                else:
                    self.core.on_setpoint(sp, now)
            elif port == "stop":
                try:
                    id = decode_request(value)
                except ContractError:
                    id = "malformed_stop"
                self.core.on_stop(id, now)
            elif port == "estop":
                self.core.on_estop(decode_estop(value), now)
            elif port == "release":
                try:
                    self.core.on_release(decode_request(value), now)
                except ContractError as exc:
                    print(f"[dora-mujoco] release ignored: {exc}")
            elif port == "control_input":
                if self.control_input_warnings == 0:
                    print("[dora-mujoco] WARNING: control_input is ignored: with ROBOT_DESCRIPTION set the arm "
                          "follows joint_setpoint (arm controller contract)")
                    self.control_input_warnings += 1
        elif kind == "INPUT_CLOSED":
            self.core.on_upstream_lost(event["id"], now)
        elif kind == "NODE_FAILED":
            for port in event.get("affected_input_ids") or []:
                self.core.on_upstream_lost(port, now)
        elif kind == "STOP":
            return False
        self.send_status(now)
        return True

    def on_tick(self, now: float) -> None:
        js = self.adapter.tick(now, self.step_fn)
        self.truth.write(self.wall(), {c: np.array(s.position) for c, s in js.chains.items()})
        js = self.stamper.stamp_state(js, self.adapter.read_ns)
        self.node.send_output("arm_joint_state", encode(js))

    def send_status(self, now: float) -> None:
        s = self.adapter.status(now)
        changed = self.last_status is None or dataclasses.replace(s, stamp=0.0) != self.last_status
        if changed or now - self.last_status_t >= STATUS_PERIOD_S - 1e-9:
            # the newest measurement's read time, so a status sent between ticks never runs ahead of it
            stamped = self.stamper.stamp_status(dataclasses.replace(s, stamp=self.wall()), self.adapter.read_ns)
            self.node.send_output("arm_status", encode(stamped))
            self.last_status, self.last_status_t = dataclasses.replace(s, stamp=0.0), now

    def close(self) -> None:
        self.truth.close()


def contract_node_from_env(sim, env: Mapping[str, str], out: Callable,
                           clock: Callable[[], float] = time.monotonic,
                           wall: Callable[[], float] = time.time) -> Optional[ContractNode]:
    """The contract ports when ``ROBOT_DESCRIPTION`` is set, else ``None`` (dora-mujoco's old behaviour).

    ``ARM_JOINT_MAP``: joint map file (optional); ``SIM_INITIAL_POSE``: named pose of the description to start in
    (optional; wins over the model's keyframe); ``ARM_TRUTH_LOG``: truth log for the L1 checks (optional).
    """
    path = env.get("ROBOT_DESCRIPTION")
    if not path:
        return None
    desc = load_arm_description(Path(path))
    map_path = env.get("ARM_JOINT_MAP")
    joint_map = JointMap.load(sim.model, desc, Path(map_path) if map_path else None)
    fit_damping(sim.model, joint_map, desc)
    pose = env.get("SIM_INITIAL_POSE")
    if pose:
        set_initial_pose(sim.model, sim.data, joint_map, desc, pose)
    # CLOCK_MONOTONIC ns; with an injected clock (tests) the clock itself
    mono_ns = time.monotonic_ns if clock is time.monotonic else (lambda: int(round(clock() * 1e9)))
    adapter = MujocoArmAdapter(sim, joint_map, make_core(desc), wall=wall, desc=desc, mono_ns=mono_ns)
    truth = TruthLog(Path(env["ARM_TRUTH_LOG"]) if env.get("ARM_TRUTH_LOG") else None)
    print(f"[dora-mujoco] arm controller contract {CONTRACT_VERSION}, setpoint mode: {desc.name}, chains "
          + ", ".join(f"{c}={list(n)}" for c, n in joint_map.mujoco_names.items())
          + (f", initial pose {pose!r}" if pose else ""))
    return ContractNode(adapter, out, truth, clock, wall, step_fn=getattr(sim, "step_simulation", None))
