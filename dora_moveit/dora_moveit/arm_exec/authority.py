"""arm-exec/2 authority of one stop domain (an arm and its optional gripper): the control epoch, the latch, the fences
(``revoke``, ``retire``), health and lease deadlines, and ``rearm`` (docs/ARM_EXEC.md, "Authority state" and
"Fences, receipts and rearm").

A pure layer (Ruling B4): it never reads a clock (every time is ``now_ns``), does no I/O and imports no dora, socket
or time. The server supplies the ``stop`` and ``finalize_all`` callbacks, the motion a ``retire`` names, the gate
status and the stop evidence; this module decides, in the Design's order, what is refused, what stops and what is
recorded.

An op's reply is its value or an ``ArmError``; an ``ArmError`` always has a ``code`` key and no value here has one.

Readings the Design leaves open are chosen toward refusing or stopping:

* Scope runs before the operation-id and attempt-id replays (as rearm's order 1, 2).
* Only acknowledged fences are operation records: a refused revoke or retire runs again when retried. Every rearm
  answer after the replay check (orders 3-11, refusals included) is the attempt's final result (one hop: final at
  once), so a refused attempt never arms later; a new ``attempt_id`` is needed.
* A revoke latches and needs a revoke until its stop was sent; a retire whose stop raises latches and needs a
  revoke. The exception propagates (no reply: the outcome is unknown). The server's own stops that nothing sends
  again (cancel, and the stop after a dispatch whose driver call raised) do the same through ``stop_failed``.
* The gate is level-triggered: every tick (and every rearm) that sees it latched sets ``needs_revoke``. A revoke
  taken while the operator estop is held (the last gate level a tick or a rearm observed was latched) is voided: it
  still stops, finalizes and acknowledges, but leaves ``needs_revoke`` set; the gateway revokes again after the
  release. Before the first observation the level counts as released.
* ``max_pending`` never evicts the latest revoke, the latest rearm attempt or the record just added; those may keep
  the count above the bound (at most two), because revoke and rearm are never refused for capacity.
* Rearm order 11 takes a positive system role only when its ``stop_id`` is the latest revoke's stop; any other
  verdict that is not a schema ``BACKEND_UNCONFIRMED`` detail answers ``STOP_PENDING``.
"""

import copy
from typing import TYPE_CHECKING, Callable, Dict, List, NamedTuple, Optional, Protocol, Tuple

from dora_moveit.arm_exec.codec import WireError, canonical, u64, u64_str
from dora_moveit.arm_exec.config import ArmExecConfig

if TYPE_CHECKING:
    from dora_moveit.arm_exec.samples import Verdict

STOP_ID_PREFIX = "arm-exec"
STOP_KINDS = ("c", "l", "h", "d")  # cancel, lease, health, deadline (Ruling B17); fences use f<fence_seq>

# The schema's BACKEND_UNCONFIRMED details (contracts/arm_exec_v2.schema.json, ArmError); a test keeps them equal.
UNCONFIRMED_DETAILS = frozenset((
    "UNSTAMPED", "SEQ_GAP", "NEW_INSTANCE", "BOOT_MISMATCH", "STAMP_BACKWARDS", "NO_FENCE_STOP", "STOP_FAILED",
    "STOP_BEFORE_FENCE", "MOTION_ACTIVE", "GRIPPER_FAULT", "NO_GRIPPER_STATE", "JOINTS_MISSING",
))


class MotionView(Protocol):
    """What ``retire`` reads of a motion (Ruling B2; the server's ``ExecRecord`` satisfies it)."""

    motion_id: str
    task_id: str
    resource: str
    active: bool
    revoked_by: Optional[int]  # the fence_seq of the revoke that finalized it
    needs_proof: bool  # executed and not plan only: it may have moved the arm (the settle stop)


class FenceInfo(NamedTuple):
    ack: dict  # the FenceAck
    stop_id: Optional[str]  # None: a retire that sent no stop (Q1; settle stop: plan only, or another motion ACTIVE)
    kind: str  # "revoke" | "retire"


def _error(code: str, detail: Optional[str] = None) -> dict:
    return {"code": code} if detail is None else {"code": code, "detail": detail}


def _refused(detail: str) -> dict:
    return {"code": "REFUSED", "detail": detail}


def _same(a, b) -> bool:
    """JSON identity: the canonical encodings are byte-equal."""
    try:
        return canonical(a) == canonical(b)
    except WireError:
        return False


def _num(params, key: str) -> Optional[int]:
    try:
        return u64(params[key])
    except (KeyError, TypeError, WireError):
        return None


class Authority:
    def __init__(self, config: ArmExecConfig, binding: dict):
        self.config = config
        self.binding = copy.deepcopy(binding)
        self.simulated = config.simulated
        self.control_epoch = 1
        self.latched = True
        self.needs_revoke = True
        self.fence_seq = 0
        self.stop_revision: Optional[int] = None  # the latest revoke's
        self.health_until: Optional[int] = None
        self._inst8 = str(binding["backend_instance"])[:8]
        self._stop_n = {kind: 0 for kind in STOP_KINDS}
        self._health_seq: Optional[int] = None
        self._health_pulse: Optional[dict] = None
        # operation records, oldest first: ("fence", fence_seq) or ("attempt", attempt_id)
        self._records: List[Tuple[str, object]] = []
        self._fences: Dict[int, FenceInfo] = {}
        self._ops: Dict[str, int] = {}  # operation_id -> fence_seq
        self._attempts: Dict[str, Tuple[dict, dict]] = {}  # attempt_id -> (params, result)
        self._latest_revoke: Optional[int] = None
        self._latest_attempt: Optional[str] = None
        self._gate_latched = False  # the last gate level a tick or a rearm observed

    # ------------------------------------------------------------ scope

    def _scope(self, params, epoch: Optional[str], simulated_required: bool) -> Optional[dict]:
        if not isinstance(params, dict) or not _same(params.get("binding"), self.binding):
            return _error("BACKEND_IDENTITY", "binding")
        if "simulated" in params or simulated_required:
            if params.get("simulated") is not self.simulated:
                return _error("BACKEND_IDENTITY", "simulated")
        if epoch is not None:
            n = _num(params, "control_epoch")
            if n is None or (n > self.control_epoch if epoch == "le" else n != self.control_epoch):
                return _error("BACKEND_IDENTITY", "control_epoch")
        return None

    def check_scope(self, params: dict, revoke: bool = False) -> Optional[dict]:
        """``BACKEND_IDENTITY`` unless the binding equals this one, ``simulated`` (when the op carries it) equals the
        config's, and ``control_epoch`` equals the current epoch (``revoke``: is not above it). ``health`` and
        ``rearm`` carry no ``control_epoch`` (Ruling B12) and check their own scope."""
        return self._scope(params, "le" if revoke else "eq", False)

    # ------------------------------------------------------------ stop ids

    def _fence_stop_id(self, fence_seq: int) -> str:
        return f"{STOP_ID_PREFIX}:f{fence_seq}:{self._inst8}"

    def next_stop_id(self, kind: str) -> str:
        """A new adapter stop id ``arm-exec:<kind><n>:<inst8>`` for a cancel (``c``), lease (``l``), health (``h``)
        or deadline (``d``) stop; ``n`` counts per kind from 1."""
        if kind not in STOP_KINDS:
            raise ValueError(f"stop kind must be one of {STOP_KINDS}, not {kind!r}")
        self._stop_n[kind] += 1
        return f"{STOP_ID_PREFIX}:{kind}{self._stop_n[kind]}:{self._inst8}"

    # ------------------------------------------------------------ records

    def fence(self, fence_seq: int) -> Optional[FenceInfo]:
        info = self._fences.get(fence_seq)
        return None if info is None else FenceInfo(copy.deepcopy(info.ack), info.stop_id, info.kind)

    def latest_revoke(self) -> Optional[FenceInfo]:
        return None if self._latest_revoke is None else self.fence(self._latest_revoke)

    def _protected(self, record: Tuple[str, object]) -> bool:
        return record == ("fence", self._latest_revoke) or record == ("attempt", self._latest_attempt)

    def _room_for_retire(self) -> bool:
        """A new retire fits unless it would need the latest revoke or the latest rearm attempt evicted."""
        return sum(1 for r in self._records if self._protected(r)) + 1 <= self.config.max_pending

    def _evict(self) -> None:
        """Drop the oldest record that is neither the latest revoke, the latest rearm attempt nor the record just
        added, whatever its kind, until at most ``max_pending`` are kept. Kind does not order eviction: a gateway
        replays the retire of the motion it is settling after that motion's revoke, so evicting retires before older
        revokes and attempts made every new retire go once those filled the records."""
        newest = self._records[-1]
        while len(self._records) > self.config.max_pending:
            candidates = [r for r in self._records if r != newest and not self._protected(r)]
            if not candidates:
                return  # only the latest revoke, the latest attempt and the newest record are left
            victim = candidates[0]
            self._records.remove(victim)
            if victim[0] == "fence":
                info = self._fences.pop(victim[1])
                del self._ops[info.ack["request"]["operation_id"]]
            else:
                del self._attempts[victim[1]]

    def _record_fence(self, seq: int, info: FenceInfo) -> dict:
        self._fences[seq] = info
        self._ops[info.ack["request"]["operation_id"]] = seq
        self._records.append(("fence", seq))
        if info.kind == "revoke":
            self._latest_revoke = seq
        self._evict()
        return copy.deepcopy(info.ack)

    def _replay(self, req: dict) -> Optional[dict]:
        """Same ``operation_id`` again: identical params get the original FenceAck, different params a conflict."""
        seq = self._ops.get(req.get("operation_id"))
        if seq is None:
            return None
        ack = self._fences[seq].ack
        return copy.deepcopy(ack) if _same(req, ack["request"]) else _refused("OPERATION_CONFLICT")

    def superseded(self, requested_operation_id: str) -> dict:
        """The ``FENCE_SUPERSEDED`` error naming the latest revoke (``REFUSED`` ``LATCHED`` when there is none)."""
        return self._superseded(requested_operation_id, self._latest_revoke)

    def _superseded(self, requested_operation_id: str, fence_seq: Optional[int]) -> dict:
        info = self._fences.get(fence_seq) if fence_seq is not None else None
        if info is None or info.kind != "revoke":
            info, fence_seq = self._fences.get(self._latest_revoke), self._latest_revoke
        if info is None:  # no revoke to name (a motion exists only after a rearm, which needs one): refuse
            return _refused("LATCHED")
        return {"code": "FENCE_SUPERSEDED",
                "superseded": {"binding": copy.deepcopy(self.binding), "simulated": self.simulated,
                               "requested_operation_id": requested_operation_id,
                               "current_operation_id": info.ack["request"]["operation_id"],
                               "current_fence_seq": u64_str(fence_seq), "ack_pending": False}}

    def _ack(self, req: dict, receipt: dict, seq: int, now_ns: int) -> dict:
        return {"request": copy.deepcopy(req), "receipt": receipt, "fence_seq": u64_str(seq),
                "applied_fence_seq": u64_str(seq), "ack_at_ns": u64_str(now_ns)}

    # ------------------------------------------------------------ fences

    def revoke(self, req: dict, now_ns: int, stop: Callable[[str], None],
               finalize_all: Callable[[str], None]) -> dict:
        """Fence the whole domain: stop, finalize every ACTIVE motion (``finalize_all("revoked")``, called after the
        stop with ``fence_seq`` already the new fence), latch. This revoke is the fresh fence a rearm needs, unless
        the operator estop is held (the last gate level observed was latched): then it is voided and the gateway
        revokes again after the release."""
        err = self._scope(req, "le", True)
        if err is not None:
            return err
        replay = self._replay(req)
        if replay is not None:
            return replay
        rev = _num(req, "stop_revision")
        if rev is None:
            return _error("BAD_REQUEST")
        if self.stop_revision is not None and rev < self.stop_revision:
            return self._superseded(req["operation_id"], self._latest_revoke)
        self.fence_seq += 1
        seq = self.fence_seq
        stop_id = self._fence_stop_id(seq)
        self.latched = True
        self.needs_revoke = True  # until this fence's stop was sent
        stop(stop_id)
        finalize_all("revoked")
        self.needs_revoke = self._gate_latched  # a revoke during a held estop is voided
        self.stop_revision = rev
        receipt = {"robot_id": self.binding["robot_id"], "backend_instance": self.binding["backend_instance"],
                   "control_epoch": req["control_epoch"], "resources": list(self.binding["resources"]),
                   "revoked": True}
        return self._record_fence(seq, FenceInfo(self._ack(req, receipt, seq, now_ns), stop_id, "revoke"))

    def retire(self, req: dict, now_ns: int, motion: Optional[MotionView], stop: Callable[[str], None],
               any_active: bool = True) -> dict:
        """Fence one task's motion; never latches. A fence stop when the motion is ACTIVE (the server then ends it
        ``retired`` and the sibling's ACTIVE motion ``domain_stop``) or, the settle stop, when it ended after it
        executed and nothing in the stop domain is ACTIVE (``any_active`` false; the record stays as it is). Any
        other retire sends no stop, as before the settle stop, and so does a caller that does not pass
        ``any_active``."""
        err = self._scope(req, "eq", True)
        if err is not None:
            return err
        replay = self._replay(req)
        if replay is not None:
            return replay
        if motion is None or motion.motion_id != req["motion_id"] or motion.task_id != req["task_id"]:
            return _error("NOT_FOUND")
        if motion.revoked_by is not None:
            return self._superseded(req["operation_id"], motion.revoked_by)
        if self.latched:
            return self._superseded(req["operation_id"], self._latest_revoke)
        if not self._room_for_retire():
            return _refused("CAPACITY")
        self.fence_seq += 1
        seq = self.fence_seq
        stop_id = None
        if motion.active or (motion.needs_proof and not any_active):
            stop_id = self._fence_stop_id(seq)
            try:
                stop(stop_id)
            except BaseException:
                self.stop_failed()
                raise
        receipt = {"robot_id": self.binding["robot_id"], "backend_instance": self.binding["backend_instance"],
                   "control_epoch": req["control_epoch"], "resource": motion.resource, "task_id": req["task_id"],
                   "motion_id": req["motion_id"], "retired": True}
        return self._record_fence(seq, FenceInfo(self._ack(req, receipt, seq, now_ns), stop_id, "retire"))

    def stop_failed(self) -> None:
        """A stop that raised and that nothing sends again (a retire's fence stop, the server's cancel stop, the stop
        after a dispatch whose driver call raised): the domain may still move, so it latches and needs a revoke. Only
        revoke, evidence and rearm (which prove the domain stopped) arm it again."""
        self.latched = True
        self.needs_revoke = True

    # ------------------------------------------------------------ health and leases

    def health_current(self, now_ns: int) -> bool:
        """A current health pulse: ``now_ns`` is below ``health_until``."""
        return self.health_until is not None and now_ns < self.health_until

    def health(self, pulse: dict, now_ns: int) -> dict:
        """A HealthPulse: ``{}`` or an ArmError. It sets ``health_until`` and never clears a latch."""
        err = self._scope(pulse, None, True)
        if err is not None:
            return err
        seq, issued, until = _num(pulse, "sequence"), _num(pulse, "issued_at_ns"), _num(pulse, "valid_until_ns")
        if seq is None or issued is None or until is None:
            return _error("BAD_REQUEST")
        if self._health_seq is not None:
            if seq < self._health_seq:
                return _refused("HEALTH")
            if seq == self._health_seq:
                return {} if _same(pulse, self._health_pulse) else _refused("HEALTH")
        if not issued <= now_ns < until or until - now_ns > self.config.health_max_ttl_ns:
            return _refused("HEALTH")
        self._health_seq = seq
        self._health_pulse = copy.deepcopy(pulse)
        self.health_until = until
        return {}

    def lease_ok(self, sequence: int, valid_until_ns: int, last: Optional[int], now_ns: int) -> bool:
        """A lease (``last`` None: dispatch, sequence 1) or a renewal (sequence ``last`` + 1), valid for at most
        ``lease_max_ttl_ns`` from now."""
        expected = 1 if last is None else last + 1
        return sequence == expected and now_ns < valid_until_ns <= now_ns + self.config.lease_max_ttl_ns

    def on_tick(self, now_ns: int, gate_latched: bool, leases: Dict[str, int],
                deadlines: Optional[Dict[str, int]] = None) -> List[Tuple[str, str]]:
        """The stops due: ``("health", stop_id)`` when an armed domain's health lapsed (it latches and needs a
        revoke), then per motion the earlier of a lapsed lease (``("lease", motion_id)``) and a passed hard deadline
        (``("deadline", motion_id)``, Ruling B17; on a tie the deadline), earliest first; neither latches. A latched
        gate latches and needs a revoke (arm_api settles the motions); its level is kept for ``revoke``."""
        actions: List[Tuple[str, str]] = []
        if not self.latched and not self.health_current(now_ns):
            self.latched = True
            self.needs_revoke = True
            actions.append(("health", self.next_stop_id("h")))
        self._gate_latched = bool(gate_latched)
        if gate_latched:
            self.latched = True
            self.needs_revoke = True
        deadlines = deadlines or {}
        due: List[Tuple[int, str, str]] = []
        for motion_id in set(leases) | set(deadlines):
            passed = [(at, rank, kind) for at, rank, kind in ((deadlines.get(motion_id), 0, "deadline"),
                                                               (leases.get(motion_id), 1, "lease"))
                      if at is not None and now_ns >= at]
            if passed:
                at, _, kind = min(passed)
                due.append((at, motion_id, kind))
        actions.extend((kind, motion_id) for _, motion_id, kind in sorted(due))
        return actions

    # ------------------------------------------------------------ rearm

    def rearm(self, params: dict, now_ns: int, gate: Optional[dict], system: "Verdict") -> dict:
        """``{attempt, fence}`` -> RearmResult or ArmError, checked in the Design's order 1-11. ``gate`` is arm_api's
        fresh gate status (None when there is none); ``system`` is the latest revoke's system-role verdict."""
        attempt = params.get("attempt") if isinstance(params, dict) else None
        err = self._scope(attempt, None, True)  # 1
        if err is not None:
            return err
        attempt_id = attempt.get("attempt_id")
        if not isinstance(attempt_id, str):
            return _error("BAD_REQUEST")
        if attempt_id in self._attempts:  # 2
            recorded_params, result = self._attempts[attempt_id]
            return copy.deepcopy(result) if _same(params, recorded_params) else _refused("OPERATION_CONFLICT")
        result = self._rearm_checks(params, attempt, now_ns, gate, system)
        if result is None:
            return _error("BAD_REQUEST")
        self._attempts[attempt_id] = (copy.deepcopy(params), copy.deepcopy(result))
        self._records.append(("attempt", attempt_id))
        self._latest_attempt = attempt_id
        self._evict()
        return result

    def _rearm_checks(self, params: dict, attempt: dict, now_ns: int, gate: Optional[dict],
                      system: "Verdict") -> Optional[dict]:
        expected, new = _num(attempt, "expected_epoch"), _num(attempt, "new_epoch")
        rev, d_adapter = _num(attempt, "stop_revision"), _num(attempt, "D_adapter")
        if expected is None or new is None or rev is None or d_adapter is None or new <= expected:
            return None
        if not isinstance(gate, dict) or not isinstance(gate.get("latched"), bool):  # 3
            return _error("GATE_UNKNOWN")
        self._gate_latched = gate["latched"]
        if gate["latched"]:
            self.latched = True  # a latched gate observed: as on a tick
            self.needs_revoke = True
            return _error("ESTOP_ACTIVE")
        if not self.latched:  # 4
            return _refused("NOT_LATCHED")
        if expected != self.control_epoch:  # 5
            return _error("BACKEND_IDENTITY", "expected_epoch")
        if self.needs_revoke:  # 6
            return _refused("REVOKE_REQUIRED")
        latest = self._fences.get(self._latest_revoke)
        fence = params.get("fence")
        request = fence.get("request") if isinstance(fence, dict) else None
        cited = request.get("operation_id") if isinstance(request, dict) else None
        if not isinstance(cited, str):
            cited = attempt["attempt_id"]
        if latest is None or not _same(fence, latest.ack):  # 7
            return self._superseded(cited, self._latest_revoke)
        if rev != self.stop_revision:  # 8
            return self._superseded(cited, self._latest_revoke)
        if now_ns >= d_adapter:  # 9
            return _refused("DEADLINE")
        if not self.health_current(now_ns):  # 10
            return _refused("HEALTH")
        kind = getattr(system, "kind", None)  # 11
        value = getattr(system, "value", None)
        if kind == "ok" and (not isinstance(value, dict) or value.get("stop_id") != latest.stop_id):
            return _error("STOP_PENDING")  # a positive role of another stop proves nothing about this fence
        if kind != "ok":
            detail = getattr(system, "detail", None)
            if kind == "unconfirmed" and detail in UNCONFIRMED_DETAILS:
                return _error("BACKEND_UNCONFIRMED", detail)
            return _error("STOP_PENDING")
        self.control_epoch = new
        self.latched = False
        return {"attempt_id": attempt["attempt_id"], "control_epoch": u64_str(new), "armed_at_ns": u64_str(now_ns)}
