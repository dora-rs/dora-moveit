"""The arm-exec/2 server: the gateway protocol of ``arm_command`` (docs/ARM_EXEC.md).

It composes the pure layers (``codec``, ``samples``, ``authority``, ``records``) with arm_api's motion path
(``ArmCommandState``, the Driver, ``start_motion``): ``handle`` answers one request datagram, ``on_input`` feeds the
stamped ``arm_joint_state`` and ``arm_status`` streams, and ``step`` runs once per tick. Sockets and the dora loop live
in the node. In managed mode the node calls ``step`` here *in place of* arm_api's ``step``: this one runs it, after
the authority's tick (so a motion whose lease or deadline passed is ended before a late plan could run) and before
the records follow arm_api (arrival and gripper proof).

The ``# n`` comments in ``_dispatch`` number the checks as the plan does (1 scope and replay, 2 latched, 3 health,
4 lease, 4a clock domain, 4b deadline, 5 resource and kind, 6 ``motion_id`` pattern, 7 stamps, 8 arm_api);
docs/ARM_EXEC.md numbers the same order 1 to 11.

Readings the Design leaves open are chosen toward refusing, stopping or staying unconfirmed (docs/ARM_EXEC.md,
"Gateway notes"):

* A motion's frame (``arm_pose``, ``arm_relative``) is checked with resource and kind (step 5).
* Step 7 needs both stamped streams ready (``SampleStore.stream_state``) and received within ``describe.ready``'s
  freshness bound (Ruling B23) for every motion that is not plan only.
* After ``restart_required`` the positive ops answer ``BACKEND_UNCONFIRMED`` ``NEW_INSTANCE``: ``dispatch`` (not plan
  only, step 7), ``renew``, ``evidence`` and ``rearm``; and no arrival is confirmed any more.
* A dispatch whose driver call raised gets no reply (the outcome is unknown) and a stop ``arm-exec:c<n>:<inst8>``:
  a motion that may have started never runs without a record, a lease and a deadline. When that stop, or a cancel
  stop, raises, the domain latches and needs a revoke (``Authority.stop_failed``, as a retire whose stop raises).
  The motion is recorded ``ABORTED`` ``failed`` (Ruling B24): ``lookup`` and the replay answer it.
* The gate level given to the authority's tick is the last fresh one (a stale gate is no new observation).
* An evidence gripper role must come from the system role's ``source_instance`` (else ``NEW_INSTANCE``).
"""

import copy
import hashlib
import hmac
import time
from collections import OrderedDict
from typing import Callable, Dict, Optional, Union

from dora_moveit.arm_api import HISTORY_SIZE, STALE_S
from dora_moveit.arm_api.motions import MotionBook, MotionRecord
from dora_moveit.arm_api.server import (ArmCommandState, _fresh_gate, _log, _settle_all, gripper_refusal,
                                        motion_gate, start_motion, status_snapshot)
from dora_moveit.arm_api.server import step as api_step
from dora_moveit.arm_api.wire import REQ_ID_RE
from dora_moveit.arm_exec import ARRIVAL_CONFIRM_S, EVIDENCE_HISTORY_S, PROTOCOL, SCHEMA_PATH
from dora_moveit.arm_exec.authority import UNCONFIRMED_DETAILS, Authority
from dora_moveit.arm_exec.codec import canonical, load_schema, parse_strict, u64, u64_str
from dora_moveit.arm_exec.config import ArmExecConfig
from dora_moveit.arm_exec.records import ExecRecord
from dora_moveit.arm_exec.samples import JOINT_SOURCE_ID, STATUS_SOURCE_ID, SampleStore, Verdict
from dora_moveit.controller.messages import decode_state, decode_status

NS = 1_000_000_000
GENERIC_REPLY = canonical({"v": PROTOCOL, "id": "invalid", "ok": False, "value": None,
                           "error": {"code": "BAD_REQUEST"}}).encode("utf-8")
CAPABILITIES = ("arm.motion/2", "arm.lease/2", "arm.fence/2", "arm.stop_evidence/2")
GRIPPER_CAPABILITY = "gripper.motion/2"
API_REFUSALS = ("unknown_name", "limits", "step_too_long", "bad_params", "no_end_effector", "multi_chain")
_API_CODES = {"gate_unknown": "GATE_UNKNOWN", "estop_active": "ESTOP_ACTIVE", "busy": "BUSY"}
_KIND_RESOURCE = {"arm_named": "arm", "arm_joints": "arm", "arm_pose": "arm", "arm_relative": "arm",
                  "gripper": "gripper"}


def _error(code: str, detail: Optional[str] = None) -> dict:
    return {"code": code} if not detail else {"code": code, "detail": detail}


def _refused(detail: str) -> dict:
    return {"code": "REFUSED", "detail": detail}


def api_error(reply: dict) -> dict:
    """An arm_api answer that is not ``ok`` as an ArmError (dispatch step 8): ``gate_unknown``, ``estop_active`` and
    ``busy`` keep their meaning; a ``refused`` reason of arm_api's list keeps it (``duplicate_motion_id`` is
    ``DUPLICATE_MOTION_ID``); a gripper command the gate dropped while latched is ``ESTOP_ACTIVE``. Anything else
    (an adapter's parameter refusal, an unexpected answer) is ``REFUSED`` ``bad_params``: nothing was started."""
    result, reason = reply.get("result"), reply.get("reason")
    reason = reason if isinstance(reason, str) else ""
    if result in _API_CODES:
        return _error(_API_CODES[result], reason)
    if result == "refused":
        if reason in API_REFUSALS:
            return _refused(reason)
        if reason == "duplicate_motion_id":
            return _refused("DUPLICATE_MOTION_ID")
        if reason.startswith("end_effector_dropped:") and "estop" in reason:
            return _error("ESTOP_ACTIVE", reason)
    return _refused("bad_params")


def _verdict_error(verdict: Verdict) -> dict:
    if verdict.kind == "unconfirmed" and verdict.detail in UNCONFIRMED_DETAILS:
        return _error("BACKEND_UNCONFIRMED", verdict.detail)
    return _error("STOP_PENDING")  # pending, or anything that is not a schema detail: never a positive


def _api_request(motion: dict, motion_id: str) -> dict:
    """The arm_api request of a ``Motion`` (the frame is checked before: ``base`` is arm_api's only frame)."""
    kind = motion["kind"]
    if kind == "gripper":
        return {"cmd": "gripper", "motion_id": motion_id, "position": motion["position"],
                "effort": motion.get("effort")}
    req = {"motion_id": motion_id, "plan_only": motion["plan_only"]}
    if kind == "arm_named":
        req.update(cmd="move_named", name=motion["name"])
    elif kind == "arm_joints":
        req.update(cmd="move_joints", joints=dict(motion["positions"]))
    elif kind == "arm_pose":
        req.update(cmd="move_pose", position=list(motion["position"]), orientation=motion.get("orientation"))
    else:
        req.update(cmd="move_relative", dx=motion["dx"], dy=motion["dy"], dz=motion["dz"])
    return req


class ArmExecServer:
    """One stop domain (the arm and its optional gripper) served to the gateway.

    Build it right after the ``ArmCommandState``, before any request: it replaces the (empty) motion book with one
    that keeps ``max(HISTORY_SIZE, max_motions)`` records. ``clock_ns`` (default ``time.monotonic_ns``, the node's
    ``now_ns`` clock) is read once immediately before a ``revoke`` or ``retire``, whose ``ack_at_ns`` it stamps.
    """

    def __init__(self, config: ArmExecConfig, state: ArmCommandState, boot_id: str,
                 clock_ns: Optional[Callable[[], int]] = None):
        self.config = config
        self.state = state
        self.boot_id = boot_id
        self.binding = {"robot_id": config.robot_id, "boot_id": boot_id, "backend_instance": state.instance_id,
                        "resources": list(config.resources)}
        self.authority = Authority(config, self.binding)
        self.joint_names = tuple(j.name for j in state.chain.joints)
        self.samples = SampleStore(boot_id, self.joint_names, int(EVIDENCE_HISTORY_S * NS))
        self.records: "OrderedDict[str, ExecRecord]" = OrderedDict()
        self.max_records = max(HISTORY_SIZE, config.max_motions)
        state.book = MotionBook(size=self.max_records)  # R2.6: at least max_motions records
        self._gripper = "gripper" in config.resources
        self._token = config.token.encode("utf-8")
        self._schema = load_schema(SCHEMA_PATH)
        self._clock_ns = clock_ns if clock_ns is not None else time.monotonic_ns
        self._received: Dict[str, int] = {}  # port -> now_ns of the last message that decoded
        self._sample: Dict[str, Optional[dict]] = {JOINT_SOURCE_ID: None, STATUS_SOURCE_ID: None}
        self._dropping: Dict[str, bool] = {}
        self._gate_latched = False  # the level of the last fresh gate status
        self._health_stop: Optional[str] = None  # a health stop not sent yet (retried every tick)
        self._ops = {"describe": self._describe, "health": self._health, "dispatch": self._dispatch,
                     "lookup": self._lookup, "renew": self._renew, "cancel": self._cancel, "retire": self._retire,
                     "revoke": self._revoke, "evidence": self._evidence, "rearm": self._rearm, "state": self._state}

    @property
    def clock_ns(self) -> Callable[[], int]:
        """The ``now_ns`` clock: the node reads every ``now_ns`` it passes in from it (one monotonic source)."""
        return self._clock_ns

    # ------------------------------------------------------------ request

    def handle(self, raw: bytes, now: float, now_ns: int) -> Optional[bytes]:
        """The reply datagram to one request, or None: no reply when a driver call raised (the outcome is unknown;
        the gateway resolves it with ``lookup``). Never raises.

        Anything that fails before or at authentication, an unknown op, and params the schema refuses get
        ``GENERIC_REPLY``, which reflects no input. The token is compared in constant time and never logged."""
        req = self._authenticate(raw)
        if req is None:
            return GENERIC_REPLY
        op = req["op"]
        try:
            result = self._ops[op](req["params"], now, now_ns)
            if "code" in result:  # an ArmError: no value has a top-level "code"
                if result["code"] == "BAD_REQUEST":
                    return GENERIC_REPLY
                reply = {"v": PROTOCOL, "id": req["id"], "ok": False, "value": None, "error": result}
            else:
                reply = {"v": PROTOCOL, "id": req["id"], "ok": True, "value": result}
            return canonical(reply).encode("utf-8")
        except Exception as exc:  # noqa: BLE001 - never raise; the request (and its token) is not in the log
            _log(f"arm-exec/2 {op} failed, no reply", exc)
            return None

    def _authenticate(self, raw: bytes) -> Optional[dict]:
        try:
            req = parse_strict(raw)
            if not isinstance(req, dict) or not isinstance(req.get("token"), str):
                return None
            if not hmac.compare_digest(req["token"].encode("utf-8"), self._token):
                return None
            self._schema.validate("ArmRequest", req)  # the op's params decoder
        except Exception:  # noqa: BLE001 - any fault here is the generic reply
            return None
        return req

    # ------------------------------------------------------------ describe, state, lookup, health

    def _describe(self, params: dict, now: float, now_ns: int) -> dict:
        return {"protocol": PROTOCOL, "binding": copy.deepcopy(self.binding), "simulated": self.config.simulated,
                "ready": self._ready(now, now_ns), "restart_required": self.samples.restart_required,
                "control_epoch": u64_str(self.authority.control_epoch), "latched": self.authority.latched,
                "capabilities": list(CAPABILITIES) + ([GRIPPER_CAPABILITY] if self._gripper else []),
                "api_capabilities": copy.deepcopy(self.state.capabilities), "max_motions": self.config.max_motions}

    def _streams_fresh(self, now_ns: int) -> bool:
        """Both ports received a message in the last ``STALE_S`` (2.0 s): the freshness bound of ``ready`` and of
        dispatch step 7 (Ruling B23)."""
        return all(port in self._received and 0 <= now_ns - self._received[port] <= STALE_S * NS
                   for port in (JOINT_SOURCE_ID, STATUS_SOURCE_ID))

    def _ready(self, now: float, now_ns: int) -> bool:
        """A fresh gate, both stamped streams of this boot clean and received in the last 2.0 s, no restart."""
        return (self._streams_fresh(now_ns) and _fresh_gate(self.state, now) is not None
                and self.samples.stream_state() is None and not self.samples.restart_required)

    def _state(self, params: dict, now: float, now_ns: int) -> dict:
        snap = status_snapshot(self.state, now)
        joint_sample = self._sample[JOINT_SOURCE_ID]
        tool_pose = {k: snap["tool_pose"][k] for k in ("position", "orientation", "frame", "age_s")}
        tool_pose["sample"] = copy.deepcopy(joint_sample)
        gripper = None
        if snap["gripper"] is not None:
            gripper = {k: snap["gripper"].get(k) for k in ("kind", "position", "target", "id", "state", "fault",
                                                           "age_s")}
            gripper["sample"] = copy.deepcopy(self._sample[STATUS_SOURCE_ID])
        return {"binding": copy.deepcopy(self.binding), "control_epoch": u64_str(self.authority.control_epoch),
                "latched": self.authority.latched,
                "joints": {"names": snap["joints"]["names"], "positions": snap["joints"]["positions"] or [],
                           "sample": copy.deepcopy(joint_sample)},
                "tool_pose": tool_pose, "gripper": gripper, "gate": snap["gate"],
                "motions": [self._wire(er) for er in self.records.values() if er.active]}

    def _lookup(self, params: dict, now: float, now_ns: int) -> dict:
        er = self.records.get(params["motion_id"])
        return _error("NOT_FOUND") if er is None else self._wire(er)

    def _health(self, params: dict, now: float, now_ns: int) -> dict:
        return self.authority.health(params, now_ns)

    # ------------------------------------------------------------ dispatch, renew, cancel

    def _dispatch(self, params: dict, now: float, now_ns: int) -> dict:
        authority = self.authority
        err = authority.check_scope(params)  # 1
        if err is not None:
            return err
        motion_id, motion, resource = params["motion_id"], params["motion"], params["resource"]
        digest = hashlib.sha256(canonical(params).encode("utf-8")).hexdigest()
        known = self.records.get(motion_id)  # B16: a retry is a lookup, also after the end
        if known is not None:
            return self._wire(known) if known.params_digest == digest else _refused("DUPLICATE_MOTION_ID")
        if authority.latched:  # 2
            return _refused("LATCHED")
        if not authority.health_current(now_ns):  # 3
            return _refused("HEALTH")
        lease_until = u64(params["lease"]["valid_until_ns"])
        if not authority.lease_ok(1, lease_until, None, now_ns):  # 4
            return _refused("LEASE")
        valid_until = motion.get("valid_until")
        if valid_until is not None and valid_until["clock_domain"] != self.boot_id:  # 4a (B14)
            return _refused("bad_params")
        hard_deadline = now_ns + u64(motion["budget_ns"])
        if valid_until is not None:
            hard_deadline = min(hard_deadline, u64(valid_until["value_ns"]))
        if hard_deadline <= now_ns:  # 4b (B15)
            return _refused("DEADLINE")
        if _KIND_RESOURCE[motion["kind"]] != resource or \
                motion.get("frame", "base") not in self.state.capabilities["frames"]:  # 5
            return _refused("bad_params")
        if resource == "gripper" and not self._gripper:
            return _refused("no_end_effector")
        if REQ_ID_RE.fullmatch(motion_id) is None:  # 6
            return _refused("bad_params")
        plan_only = motion["plan_only"]
        if not plan_only:  # 7 (B23: a stream silent for longer than ready's bound is UNSTAMPED too)
            detail = (self.samples.stream_state() or ("NEW_INSTANCE" if self.samples.restart_required else None)
                      or (None if self._streams_fresh(now_ns) else "UNSTAMPED"))
            if detail is not None:
                return _error("BACKEND_UNCONFIRMED", detail)
        req = _api_request(motion, motion_id)
        refusal = motion_gate(self.state, req, now)  # 8: GATE_UNKNOWN, ESTOP_ACTIVE, BUSY
        if refusal is not None:
            return api_error(refusal)
        busy = self._active(resource)
        if busy is not None:  # an arm-exec record still waiting for its proof
            return _error("BUSY", f"{resource} motion {busy.motion_id} is active")
        if resource == "gripper" and plan_only:
            rec = self._plan_only_gripper(req, now)
            if isinstance(rec, dict):
                return rec
        else:
            try:
                reply = start_motion(self.state, req, now)
            except Exception:
                try:  # B24: recorded first, so neither the stop nor its failure can leave the motion unrecorded
                    self._record_failed_dispatch(params, req, digest, lease_until, hard_deadline, now, now_ns)
                finally:
                    self._stop_after_failed_dispatch()
                raise
            if reply.get("result") != "ok":
                return api_error(reply)
            rec = self.state.book.get(motion_id)
        er = ExecRecord(rec, params["task_id"], authority.control_epoch, digest, 1, lease_until, hard_deadline,
                        dispatched_ns=now_ns, joint_names=self.joint_names)
        self._add(er)
        return self._wire(er)

    def _record_failed_dispatch(self, params: dict, req: dict, digest: str, lease_until: int, hard_deadline: int,
                                now: float, now_ns: int) -> None:
        """Ruling B24: a dispatch whose driver call raised is recorded ``ABORTED`` ``failed`` with its params digest,
        in arm_api's history too: ``lookup`` and the replay (B16) answer it, so a retry never applies the motion again
        (an ``arm_relative`` step above all). ``executed`` is ``not plan_only``: a driver call that raised may have
        sent the motion. The dispatch itself still gets no reply (the outcome is unknown)."""
        motion = params["motion"]
        rec = MotionRecord(params["motion_id"], req["cmd"], params["resource"], now, plan_only=motion["plan_only"],
                           executed=not motion["plan_only"])
        rec.finish("ABORTED", "failed")
        if self.state.book.get(rec.motion_id) is None:
            self.state.book.add(rec)
        er = ExecRecord(rec, params["task_id"], self.authority.control_epoch, digest, 1, lease_until, hard_deadline,
                        override=("ABORTED", "failed"), dispatched_ns=now_ns, joint_names=self.joint_names)
        self._add(er)

    def _plan_only_gripper(self, req: dict, now: float) -> Union[MotionRecord, dict]:
        """R2.4/R2.5: arm_api's parameter checks (an ArmError when they refuse), nothing sent to the driver, the
        record SUCCEEDED at once."""
        reason = gripper_refusal(self.state, req)
        if reason is not None:
            return _refused(reason)
        if self.state.book.get(req["motion_id"]) is not None:
            return _refused("DUPLICATE_MOTION_ID")
        rec = MotionRecord(req["motion_id"], "gripper", "gripper", now, plan_only=True)
        rec.finish("SUCCEEDED")
        self.state.book.add(rec)
        return rec

    def _stop_after_failed_dispatch(self) -> None:
        """The driver call raised, perhaps after the motion reached the adapter (``send_gripper``, an arm_relative's
        ``execute``): stop the domain. When that stop raises too, the domain latches and needs a revoke
        (``Authority.stop_failed``): a motion may still run although its record is ``ABORTED`` ``failed`` (Ruling
        B24), with no lease or deadline left to stop it, so nothing dispatches again before revoke, evidence and rearm
        prove the domain stopped. The motions stay ACTIVE."""
        try:
            self._send_stop(self.authority.next_stop_id("c"))
        except BaseException as exc:
            self.authority.stop_failed()
            if not isinstance(exc, Exception):
                raise
            _log("stop after a failed dispatch", exc)  # the dispatch's own error is the one raised
            return
        self._finalize_active("CANCELED", "domain_stop")

    def _motion(self, params: dict) -> Optional[ExecRecord]:
        er = self.records.get(params["motion_id"])
        return er if er is not None and er.task_id == params["task_id"] else None

    def _renew(self, params: dict, now: float, now_ns: int) -> dict:
        err = self.authority.check_scope(params)
        if err is not None:
            return err
        er = self._motion(params)
        if er is None:
            return _error("NOT_FOUND")
        if not er.active:
            return _error("NOT_ACTIVE")
        sequence = u64(params["sequence"])
        if sequence == er.lease_seq and er.last_renew is not None and canonical(params) == canonical(er.last_renew):
            return {}
        if self.samples.restart_required:
            return _error("BACKEND_UNCONFIRMED", "NEW_INSTANCE")
        lease_until = u64(params["valid_until_ns"])
        if not self.authority.lease_ok(sequence, lease_until, er.lease_seq, now_ns):
            return _refused("LEASE")
        er.lease_seq, er.lease_until_ns, er.last_renew = sequence, lease_until, copy.deepcopy(params)
        return {}

    def _cancel(self, params: dict, now: float, now_ns: int) -> dict:
        err = self.authority.check_scope(params)
        if err is not None:
            return err
        er = self._motion(params)
        if er is None:
            return _error("NOT_FOUND")
        if not er.active:
            return _error("NOT_ACTIVE")
        try:
            self._send_stop(self.authority.next_stop_id("c"))
        except BaseException:  # the arm may still move: nothing is CANCELED, and the domain needs a revoke
            self.authority.stop_failed()
            raise  # no reply: the outcome is unknown
        self._finalize_active("CANCELED", "user")
        return self._wire(er)

    # ------------------------------------------------------------ fences, evidence, rearm

    def _ack_now(self, now_ns: int) -> int:
        """The ack time: the clock read immediately before the fence and its stop (never before ``now_ns``)."""
        return max(now_ns, self._clock_ns())

    def _revoke(self, params: dict, now: float, now_ns: int) -> dict:
        return self.authority.revoke(params, self._ack_now(now_ns), self._send_revoke_stop, self._finalize_revoked)

    def _send_revoke_stop(self, stop_id: str) -> None:
        """A revoke's fence stop; once it was sent its report is pinned (Ruling B22), so the confirmation a rearm
        cites never expires with the history, and the pin of the older revoke is released. A stop that raises pins
        nothing: that revoke leaves ``needs_revoke`` set."""
        self._send_stop(stop_id)
        self.samples.pin_stop(stop_id)

    def _finalize_revoked(self, reason: str) -> None:
        self._finalize_active("CANCELED", reason, revoked_by=self.authority.fence_seq)

    def _retire(self, params: dict, now: float, now_ns: int) -> dict:
        motion = self.records.get(params["motion_id"])
        before = self.authority.fence_seq
        was_active = motion is not None and motion.active
        ack = self.authority.retire(params, self._ack_now(now_ns), motion, self._send_stop,
                                    any_active=self._any_active())
        if "code" not in ack and self.authority.fence_seq != before:  # a new fence, not a replay
            info = self.authority.fence(u64(ack["fence_seq"]))
            # the motion was ACTIVE: its fence stop was sent. A settle stop (2.1: an ended executed motion, nothing
            # ACTIVE) leaves every record as it is.
            if info is not None and info.stop_id is not None and was_active:
                self._finalize(motion, "CANCELED", "retired")
                self._finalize_active("CANCELED", "domain_stop")
        return ack

    def _evidence(self, params: dict, now: float, now_ns: int) -> dict:
        err = self.authority.check_scope(params)
        if err is not None:
            return err
        fence_seq = u64(params["after_fence_seq"])
        info = self.authority.fence(fence_seq)
        if info is None:
            return _error("NOT_FOUND")
        latest = self.authority.latest_revoke()
        if latest is not None and u64(latest.ack["fence_seq"]) > fence_seq:
            return self.authority.superseded(info.ack["request"]["operation_id"])
        window_ns = u64(params["window_ns"])
        if not 1 <= window_ns <= int(EVIDENCE_HISTORY_S * NS):
            return _refused("bad_params")
        if self.samples.restart_required:
            return _error("BACKEND_UNCONFIRMED", "NEW_INSTANCE")
        ack_ns = u64(info.ack["ack_at_ns"])
        system = self.samples.system_role(info.stop_id, ack_ns, self._any_active())
        if system.kind != "ok":
            return _verdict_error(system)
        instance = system.value["source_instance"]
        after_ns = max(u64(system.value["stop_changed_at"]["value_ns"]), ack_ns)
        joint = self.samples.joint_role(after_ns=after_ns, source_instance=instance, window_ns=window_ns)
        if joint.kind != "ok":
            return _verdict_error(joint)
        roles = {"system": system.value, "joint_motion": joint.value}
        if self._gripper:
            grip = self.samples.gripper_role(after_ns)
            if grip.kind != "ok":
                return _verdict_error(grip)
            if grip.value["source_instance"] != instance:
                return _error("BACKEND_UNCONFIRMED", "NEW_INSTANCE")
            roles["gripper"] = grip.value
        return {"binding": copy.deepcopy(self.binding), "simulated": self.config.simulated,
                "control_epoch": u64_str(self.authority.control_epoch), "fence": info.ack, "roles": roles}

    def _rearm(self, params: dict, now: float, now_ns: int) -> dict:
        latest = self.authority.latest_revoke()
        if self.samples.restart_required:
            system = Verdict("unconfirmed", "NEW_INSTANCE", None)
        elif latest is None:
            system = Verdict("pending", "STOP_PENDING", None)
        else:
            system = self.samples.system_role(latest.stop_id, u64(latest.ack["ack_at_ns"]), self._any_active())
        return self.authority.rearm(params, now_ns, _fresh_gate(self.state, now), system)

    # ------------------------------------------------------------ inputs

    def on_input(self, input_id: str, value, now_ns: int) -> None:
        """Feed ``arm_joint_state`` and ``arm_status`` to the sample store; other inputs are ignored. Never raises: a
        message that does not decode is dropped (the next stamped one shows the lost ``seq``)."""
        if input_id not in (JOINT_SOURCE_ID, STATUS_SOURCE_ID):
            return
        try:
            if input_id == JOINT_SOURCE_ID:
                msg = decode_state(value)
                self.samples.on_joint_state(msg)
            else:
                msg = decode_status(value)
                self.samples.on_status(msg)
        except Exception as exc:  # noqa: BLE001
            self._sample[input_id] = None
            if not self._dropping.get(input_id):
                _log(f"{input_id} dropped", exc)
            self._dropping[input_id] = True
            return
        self._dropping[input_id] = False
        self._received[input_id] = now_ns
        source = msg.source
        if source is None or source.boot_id != self.boot_id:
            self._sample[input_id] = None  # state shows no sample: the values did not come from a stamped one
            return
        self._sample[input_id] = {
            "source_id": input_id, "source_instance": source.source_instance, "seq": u64_str(source.seq),
            "sampled_at": {"value_ns": u64_str(source.stamp_mono_ns),
                           "uncertainty_ns": u64_str(source.uncertainty_ns), "clock_domain": self.boot_id}}

    # ------------------------------------------------------------ tick

    def step(self, now: float, now_ns: int) -> None:
        """Once per tick, in place of arm_api's ``step`` (it runs it). Never raises.

        1. The authority's tick: the gate latch (ACTIVE motions ``CANCELED`` ``estop``), a health lapse (health
           stop, ``CANCELED`` ``health_expired``), lapsed leases and passed hard deadlines (their stop; the motion
           ``ABORTED`` ``lease_expired`` or ``deadline``, the sibling ``CANCELED`` ``domain_stop``). A stop that
           raises leaves the motions ACTIVE and is tried again on the next tick.
        2. arm_api's ``step``.
        3. The records follow arm_api: an executed success stays ACTIVE until a stamped sample proves it, and ends
           ``ABORTED`` ``arrival_unconfirmed`` when none does within ``ARRIVAL_CONFIRM_S``.
        """
        try:
            self._tick(now, now_ns)
        except Exception as exc:  # noqa: BLE001
            _log("arm-exec/2 tick", exc)
        api_step(self.state, now)
        try:
            self._follow(now_ns)
        except Exception as exc:  # noqa: BLE001
            _log("arm-exec/2 records", exc)

    def _tick(self, now: float, now_ns: int) -> None:
        gate = _fresh_gate(self.state, now)
        if gate is not None:
            self._gate_latched = gate.get("latched") is True
        active = [er for er in self.records.values() if er.active]
        leases = {er.motion_id: er.lease_until_ns for er in active}
        deadlines = {er.motion_id: er.hard_deadline_ns for er in active}
        actions = self.authority.on_tick(now_ns, self._gate_latched, leases, deadlines)
        if self._gate_latched:
            self._finalize_active("CANCELED", "estop")
        for kind, what in actions:
            if kind == "health":
                self._health_stop = what
            elif self._health_stop is None:  # a pending health stop ends every motion first
                self._motion_stop(kind, what)
        if self._health_stop is not None:
            self._send_stop(self._health_stop)
            self._health_stop = None
            self._finalize_active("CANCELED", "health_expired")

    def _motion_stop(self, kind: str, motion_id: str) -> None:
        er = self.records.get(motion_id)
        if er is None or not er.active:
            return
        try:
            self._send_stop(self.authority.next_stop_id("l" if kind == "lease" else "d"))
        except Exception as exc:  # noqa: BLE001 - the motion stays ACTIVE: the next tick returns it again
            _log(f"{kind} stop of {motion_id}", exc)
            return
        self._finalize(er, "ABORTED", "lease_expired" if kind == "lease" else "deadline")
        self._finalize_active("CANCELED", "domain_stop")

    def _follow(self, now_ns: int) -> None:
        for er in self.records.values():
            if er.override is None and er.rec.state == "SUCCEEDED" and er.resource == "arm" \
                    and er.final_joints() is None:
                self._finalize(er, "ABORTED", "plan_failed")  # never a success without its plan
                continue
            if not er.awaiting_proof:
                continue
            if er.confirm_deadline_ns is None:
                er.confirm_deadline_ns = now_ns + int(ARRIVAL_CONFIRM_S * NS)
            if not self.samples.restart_required:
                er.measured = self._proof(er)
            if er.measured is None and now_ns >= er.confirm_deadline_ns:
                self._finalize(er, "ABORTED", "arrival_unconfirmed")

    def _proof(self, er: ExecRecord) -> Optional[dict]:
        if er.resource == "arm":
            return self.samples.arrival(er.final_joints(), self.state.arrival_tolerance, er.dispatched_ns)
        return self.samples.gripper_sample(er.rec.handle, er.rec.result, er.dispatched_ns)

    # ------------------------------------------------------------ records

    def _wire(self, er: ExecRecord) -> dict:
        return er.as_wire(self.binding["backend_instance"])

    def _add(self, er: ExecRecord) -> None:
        self.records[er.motion_id] = er
        while len(self.records) > self.max_records:  # the oldest final record goes; an ACTIVE one never
            victim = next((k for k, r in self.records.items() if not r.active and r is not er), None)
            if victim is None:
                return
            del self.records[victim]

    def _active(self, resource: str) -> Optional[ExecRecord]:
        return next((er for er in self.records.values() if er.resource == resource and er.active), None)

    def _any_active(self) -> bool:
        return any(er.active for er in self.records.values()) or bool(self.state.book.active_records())

    def _send_stop(self, stop_id: str) -> None:
        self.state.driver.stop(wait=False, id=stop_id)

    def _finalize(self, er: Optional[ExecRecord], phase: str, reason: str, revoked_by: Optional[int] = None) -> None:
        """End an ACTIVE record for good (arm_api's too, so a late plan or controller answer is dropped)."""
        if er is None or not er.active:
            return
        er.rec.finish(phase, reason)
        er.override = (phase, reason)
        if revoked_by is not None:
            er.revoked_by = revoked_by

    def _finalize_active(self, phase: str, reason: str, revoked_by: Optional[int] = None) -> None:
        for er in self.records.values():
            self._finalize(er, phase, reason, revoked_by)
        _settle_all(self.state, phase, reason)  # an arm_api motion without a record (none in managed mode)
