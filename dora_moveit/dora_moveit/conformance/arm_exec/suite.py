"""arm-exec/2 on a running arm: ``dora-moveit-check arm-exec`` (docs/CONFORMANCE.md, docs/ARM_EXEC.md).

``run_arm_exec(packages, arm, workspace, work, port, operator_port, health_ttl_ns, lease_ttl_ns)`` writes an
``ARM_EXEC_CONFIG`` file (a random token per run, the two TTLs as given: no default exists), renders one dataflow (the
arm's fake adapter, the core backbone and ``arm_command`` in managed mode: app port off, the operator port and the
arm-exec/2 port given or free), runs it with ``dora run`` and drives ``arm_command`` over the wire as a gateway would:
the steps of ``checks.STEPS`` in order, each on the arm as the step before left it. Every reply is checked against the
packaged schema (``ArmReply`` and the op's value kind); a reply that is not valid fails its step.

A background ``Keeper`` sends the health pulses and lease renewals a gateway sends (from its own socket, pipelined);
the steps turn it on and off. Before the steps the suite exercises the operator port's ``stop``, ``estop`` and
``release`` once, untimed (the first message on each output after start can take about a second longer).

The flow goes to ``<workspace>/flows/arm_exec_<arm>/``; the report (``report.json``, the config without its token)
and the dora log to ``<work>/arm_exec/``. The config file is written there too (mode 0600) and removed after the run.
Motion ids are readable: ``ax-<what>-<n>``.
"""

from __future__ import annotations

import itertools
import json
import os
import secrets
import socket
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

from dora_moveit.arm_api import APP_PORT_ENV, MANAGED_REASON, OPERATOR_PORT_ENV
from dora_moveit.arm_api.capabilities import commandable_chain
from dora_moveit.arm_api.wire import GATED_CMDS
from dora_moveit.arm_exec import ARM_EXEC_CONFIG_ENV, PROTOCOL, SCHEMA_PATH
from dora_moveit.arm_exec.codec import Schema, load_schema
from dora_moveit.conformance.arm_api.suite import (_free_port_except, find_fake, free_udp_port, start_dataflow,
                                                   stop_dataflow, with_arm_command)
from dora_moveit.conformance.arm_check.report import Check, write_report
from dora_moveit.conformance.arm_exec.checks import (
    BOOT_BUDGET_S, BUDGET_FRACTION, ESTOP_REASON, ESTOP_WITHIN_S, EVIDENCE_WINDOW_NS, EVIDENCE_WITHIN_S,
    EXECUTING_LEAD_S, GRIPPER_STEP, HEALTH_PERIOD, KEEPER_REPLY_S, LAPSE_SLACK_S, LEASE_LAPSE_S, MIN_BUDGET_NS,
    MIN_LEASE_NS, MOTION_BUDGET_S, PAST_NS, PLAN_END_TOL_RAD, POLL_S, REACH_TOL, REARM_D_NS, RELEASE_WITHIN_S,
    RENEW_PERIOD, REPLY_TIMEOUT_S, SETTLE_S, STEP_IDS, STILL_EPS, STILL_TAIL_S, WARM_UP_TIMEOUT_S, WATCH_S,
    ReplyError, brief, check_reply, distance, exec_config, far_joints, far_pose, gripper_motion, joint_ranges,
    joints_motion, max_abs_diff, named_motion, still)
from dora_moveit.conformance.arm_l1.run import UsageError, dora_env, find_dora
from dora_moveit.conformance.arm_l2.suite import TRACEBACK
from dora_moveit.controller.source_stamps import host_boot_id
from dora_moveit.description.arm import Chain, DescriptionError
from dora_moveit.description.package import Package, PackageError
from dora_moveit.render.render import FlowRequest, Rendered, RenderError, render_flow, write_rendered
from dora_moveit.tools.arm_client import ArmApiError, ArmClient

APP_NAME = "arm_command"
NS = 1_000_000_000
_PREFIX = f"ax{secrets.token_hex(3)}"  # request ids: a random prefix per process
_REQUEST_NUMBERS = itertools.count(1)


def _request_id() -> str:
    return f"{_PREFIX}-{next(_REQUEST_NUMBERS)}"


def _reply_id(data: bytes) -> Optional[str]:
    try:
        reply = json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    return reply.get("id") if isinstance(reply, dict) and isinstance(reply.get("id"), str) else None


def _now_ns() -> int:
    return time.monotonic_ns()  # the host's monotonic clock: arm_command's now_ns clock (same host, loopback)


# ------------------------------------------------------------------ the client and the keeper

class ExecError(Exception):
    """No reply within the timeout (or nothing listens on the port)."""


class ExecClient:
    """One arm-exec/2 request at a time from one loopback socket; every reply is checked (``check_reply``)."""

    def __init__(self, port: int, token: str, schema: Schema, timeout: float = REPLY_TIMEOUT_S,
                 host: str = "127.0.0.1"):
        self.port, self.token, self.schema, self.timeout, self.host = port, token, schema, timeout, host
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))

    def request(self, op: str, params: dict, timeout: Optional[float] = None, token: Optional[str] = None,
                generic: bool = False) -> dict:
        """Send ``op`` and return its checked reply; replies with another id (late ones) are skipped. ``ExecError``
        when none arrives within ``timeout``; ``ReplyError`` when the reply is not valid. ``token`` replaces the
        configured one (the wrong-token check), ``generic`` expects the generic reply."""
        rid = _request_id()
        req = {"v": PROTOCOL, "id": rid, "token": self.token if token is None else token, "op": op, "params": params}
        self.schema.validate("ArmRequest", req)  # the suite's own request: a fault here is the suite's
        wait = self.timeout if timeout is None else timeout
        deadline = time.monotonic() + wait
        try:
            self.sock.sendto(json.dumps(req).encode("utf-8"), (self.host, self.port))
        except OSError as exc:
            raise ExecError(f"no reply to {op} from {self.host}:{self.port}: {exc}") from None
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ExecError(f"no reply to {op} from {self.host}:{self.port} within {wait} s")
            self.sock.settimeout(remaining)
            try:
                data = self.sock.recv(65536)
            except socket.timeout:
                continue
            except OSError as exc:  # e.g. connection refused: nothing listens there (yet)
                raise ExecError(f"no reply to {op} from {self.host}:{self.port}: {exc}") from None
            if _reply_id(data) not in (rid, "invalid", None):
                continue  # a late reply to an earlier request
            return check_reply(self.schema, op, data, rid, generic=generic)

    def close(self) -> None:
        self.sock.close()


class Keeper(threading.Thread):
    """A gateway's keep-alive on a background thread, from its own socket, pipelined (sent when due; the replies
    matched by id as they come, each checked against the schema):

    - while on, a health pulse every ``HEALTH_PERIOD`` of ``health_ttl_ns``, each valid for ``health_ttl_ns`` from
      when it is sent, the sequence +1 each (``next_health_sequence`` lets the steps take one);
    - for each motion given to ``renew``, a renewal every ``period_s`` (sequence 2, 3, ...), valid for ``ttl_ns``.

    A renewal answered ``NOT_ACTIVE`` or ``NOT_FOUND`` ends that motion's renewals (it ended). Any other refusal, a
    refused pulse, a reply that is not valid and a request without a reply within ``KEEPER_REPLY_S`` are faults."""

    def __init__(self, port: int, token: str, schema: Schema, health_ttl_ns: int, period_s: float = 0.01,
                 host: str = "127.0.0.1"):
        super().__init__(daemon=True, name="arm-exec-keeper")
        self.port, self.token, self.schema, self.host = port, token, schema, host
        self.health_ttl_ns, self.period_s = int(health_ttl_ns), period_s
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self._lock = threading.Lock()
        self._halt = threading.Event()
        self._health: Optional[dict] = None
        self._health_next = 0.0
        self._health_seq = 0
        self._health_until = 0
        self._health_accepted = 0
        self._renews: Dict[str, dict] = {}
        self._accepted: Dict[str, List[Tuple[int, int]]] = {}
        self._pending: Dict[str, Tuple[str, Optional[str], int, int, float]] = {}
        self._faults: List[str] = []

    # -- the steps' side

    def next_health_sequence(self) -> int:
        with self._lock:
            self._health_seq += 1
            return self._health_seq

    def health_on(self, binding: dict, simulated: bool) -> None:
        with self._lock:
            self._health = {"binding": binding, "simulated": simulated}
            self._health_next = 0.0

    def health_off(self, wait_s: float = KEEPER_REPLY_S) -> int:
        """No more pulses; waits (up to ``wait_s``) for the replies to the pulses sent; the newest ``valid_until_ns``
        of an accepted pulse."""
        with self._lock:
            self._health = None
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            with self._lock:
                if not any(p[0] == "health" for p in self._pending.values()):
                    break
            time.sleep(0.01)
        with self._lock:
            return self._health_until

    def health_accepted(self) -> int:
        with self._lock:
            return self._health_accepted

    def renew(self, motion_id: str, task_id: str, binding: dict, epoch: str, ttl_ns: int, period_s: float) -> None:
        with self._lock:
            self._renews[motion_id] = {"task_id": task_id, "binding": binding, "epoch": epoch, "ttl_ns": int(ttl_ns),
                                       "period_s": period_s, "next_seq": 2, "next_at": time.monotonic() + period_s}
            self._accepted.setdefault(motion_id, [])

    def forget(self, motion_id: str) -> None:
        with self._lock:
            self._renews.pop(motion_id, None)

    def renewed(self, motion_id: str) -> List[Tuple[int, int]]:
        """``(sequence, valid_until_ns)`` of every accepted renewal of the motion."""
        with self._lock:
            return list(self._accepted.get(motion_id, []))

    def faults(self) -> List[str]:
        with self._lock:
            return list(self._faults)

    def take_faults(self) -> List[str]:
        with self._lock:
            out, self._faults = self._faults, []
            return out

    def close(self) -> None:
        self._halt.set()
        if self.is_alive():
            self.join(2.0)
        self.sock.close()

    # -- the thread

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                self._send_due()
                self._receive(time.monotonic() + self.period_s)
            except OSError:
                if self._halt.is_set():
                    return
                time.sleep(self.period_s)

    def _send_due(self) -> None:
        """Send what is due. Each request is made and registered as pending under the lock that found it due, so
        ``health_off`` either stops a pulse or waits for its reply."""
        now = time.monotonic()
        out: List[bytes] = []
        with self._lock:
            if self._health is not None and now >= self._health_next:
                self._health_seq += 1
                issued = _now_ns()
                until = issued + self.health_ttl_ns
                params = {"binding": self._health["binding"], "simulated": self._health["simulated"],
                          "sequence": str(self._health_seq), "issued_at_ns": str(issued),
                          "valid_until_ns": str(until)}
                out.append(self._register("health", None, self._health_seq, until, params))
                self._health_next = now + self.health_ttl_ns / NS * HEALTH_PERIOD
            for motion_id, r in self._renews.items():
                if now >= r["next_at"]:
                    until = _now_ns() + r["ttl_ns"]
                    params = {"binding": r["binding"], "control_epoch": r["epoch"], "task_id": r["task_id"],
                              "motion_id": motion_id, "sequence": str(r["next_seq"]), "valid_until_ns": str(until)}
                    out.append(self._register("renew", motion_id, r["next_seq"], until, params))
                    r["next_seq"] += 1
                    r["next_at"] = now + r["period_s"]
        for payload in out:
            self.sock.sendto(payload, (self.host, self.port))

    def _register(self, op: str, motion_id: Optional[str], seq: int, until: int, params: dict) -> bytes:
        rid = _request_id()
        req = {"v": PROTOCOL, "id": rid, "token": self.token, "op": op, "params": params}
        self.schema.validate("ArmRequest", req)
        self._pending[rid] = (op, motion_id, seq, until, time.monotonic())
        return json.dumps(req).encode("utf-8")

    def _receive(self, until: float) -> None:
        while True:
            self._expire()
            remaining = until - time.monotonic()
            if remaining <= 0:
                return
            self.sock.settimeout(remaining)
            try:
                data = self.sock.recv(65536)
            except socket.timeout:
                return
            except OSError:  # an ICMP error for an earlier datagram: keep going
                continue
            rid = _reply_id(data)
            with self._lock:
                entry = self._pending.pop(rid, None) if rid is not None else None
            if entry is None:
                continue
            op, motion_id, seq, until_ns, _ = entry
            try:
                reply = check_reply(self.schema, op, data, rid)
            except ReplyError as exc:
                self._fault(f"keeper: {exc}")
                continue
            with self._lock:
                if op == "health":
                    if reply["ok"]:
                        self._health_until = max(self._health_until, until_ns)
                        self._health_accepted += 1
                    else:
                        self._faults.append(f"keeper: health pulse {seq}: {brief(reply)}")
                elif reply["ok"]:
                    self._accepted[motion_id].append((seq, until_ns))
                else:
                    self._renews.pop(motion_id, None)
                    if reply["error"]["code"] not in ("NOT_ACTIVE", "NOT_FOUND"):
                        self._faults.append(f"keeper: renew {motion_id} sequence {seq}: {brief(reply)}")

    def _expire(self) -> None:
        now = time.monotonic()
        with self._lock:
            for rid, (op, motion_id, seq, _, sent) in list(self._pending.items()):
                if now - sent > KEEPER_REPLY_S:
                    del self._pending[rid]
                    what = f"health pulse {seq}" if op == "health" else f"renew {motion_id} sequence {seq}"
                    self._faults.append(f"keeper: no reply to {what} within {KEEPER_REPLY_S} s")

    def _fault(self, text: str) -> None:
        with self._lock:
            self._faults.append(text)


# ------------------------------------------------------------------ the flow

def write_exec_config(path: Path, config: dict) -> Path:
    """Write the config file, readable by its owner only (it holds the token)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(config, f)
    os.chmod(path, 0o600)
    return path


def render_arm_exec(packages: Sequence[Union[Path, Package]], adapter_name: str, workspace: Path,
                    operator_port: int, config_path: Path, name: str) -> Rendered:
    """The flow ``name``: adapter ``adapter_name``, the backbone and ``arm_command`` in managed mode (app port off,
    ``ARM_EXEC_CONFIG`` = ``config_path``). ``RenderError`` when it cannot be rendered."""
    req = FlowRequest(adapter=adapter_name, app=APP_NAME, name=name,
                      set={OPERATOR_PORT_ENV: str(operator_port), APP_PORT_ENV: "off",
                           ARM_EXEC_CONFIG_ENV: str(Path(config_path).resolve())})
    return render_flow(with_arm_command(packages), req, Path(workspace))


# ------------------------------------------------------------------ the steps

class _Fail(Exception):
    """A step's own condition failed; the message is the FAIL detail."""


def _require(ok: bool, detail: str) -> None:
    if not ok:
        raise _Fail(detail)


def _rad(values) -> str:
    return "[" + ", ".join(f"{v:.4f}" for v in values) + "]"


class _Run:
    """The steps, in order, on one running ``arm_command``; each starts from the arm as the step before left it."""

    def __init__(self, client: ExecClient, keeper: Keeper, op: ArmClient, chain: Chain, config: dict, boot_id: str):
        self.c, self.k, self.op, self.chain = client, keeper, op, chain
        self.names = [j.name for j in chain.joints]
        self.gripper = "gripper" in config["resources"]
        self.health_ttl_ns = int(config["health_max_ttl_ns"])
        self.lease_ttl_ns = int(config["lease_max_ttl_ns"])
        self.host_boot_id = boot_id
        self.binding: Optional[dict] = None
        self.epoch = 1
        self.fence_seq = 0
        self.revoke_ack: Optional[dict] = None  # the latest revoke's FenceAck (a rearm's fence)
        self.stop_revision = 0
        self.tolerance: Optional[float] = None
        self.pose: Optional[Tuple[str, List[float]]] = None
        self.moved: Optional[Tuple[str, str]] = None  # step 5's (task_id, motion_id)
        self._numbers = itertools.count(1)

    # -- requests

    def _id(self, what: str) -> str:
        return f"ax-{what}-{next(self._numbers)}"

    def ask(self, op: str, params: dict) -> dict:
        return self.c.request(op, params)

    def ok(self, op: str, params: dict, what: str = "") -> dict:
        reply = self.ask(op, params)
        _require(reply["ok"], f"{what or op}: {brief(reply)}, expected ok")
        return reply["value"]

    def err(self, op: str, params: dict, code: str, detail: Optional[str] = None, what: str = "") -> dict:
        reply = self.ask(op, params)
        error = reply.get("error") or {}
        want = f"{code} {detail}" if detail else code
        _require(not reply["ok"] and error.get("code") == code and (detail is None or error.get("detail") == detail),
                 f"{what or op}: {brief(reply)}, expected {want}")
        return error

    def describe(self) -> dict:
        return self.ok("describe", {})

    def state(self) -> dict:
        return self.ok("state", {})

    def lookup(self, motion_id: str) -> dict:
        return self.ok("lookup", {"motion_id": motion_id}, f"lookup {motion_id}")

    def joints(self) -> List[float]:
        q = self.state()["joints"]["positions"]
        _require(isinstance(q, list) and len(q) == len(self.names), f"state has no joint positions: {q!r}")
        return [float(v) for v in q]

    def lease(self, ttl_ns: int) -> dict:
        return {"sequence": "1", "valid_until_ns": str(_now_ns() + int(ttl_ns))}

    def dispatch_params(self, motion: dict, task_id: str, motion_id: str, lease_ttl_ns: Optional[int] = None,
                        resource: Optional[str] = None) -> dict:
        return {"binding": self.binding, "control_epoch": str(self.epoch), "task_id": task_id,
                "motion_id": motion_id, "resource": resource or ("gripper" if motion["kind"] == "gripper" else "arm"),
                "motion": motion, "lease": self.lease(self.lease_ttl_ns if lease_ttl_ns is None else lease_ttl_ns)}

    def renew(self, task_id: str, motion_id: str, ttl_ns: Optional[int] = None,
              period_s: Optional[float] = None) -> None:
        ttl = self.lease_ttl_ns if ttl_ns is None else int(ttl_ns)
        self.k.renew(motion_id, task_id, self.binding, str(self.epoch), ttl,
                     ttl / NS * RENEW_PERIOD if period_s is None else period_s)

    def wait_final(self, motion_id: str, timeout: float = MOTION_BUDGET_S) -> Tuple[dict, int]:
        """Poll ``lookup`` until the record is final: ``(record, time first seen final in ns)``."""
        deadline = time.monotonic() + timeout
        while True:
            rec = self.lookup(motion_id)
            if rec["phase"] != "ACTIVE":
                return rec, _now_ns()
            _require(time.monotonic() < deadline, f"{motion_id} still ACTIVE ({rec['reason']}) after {timeout:.0f} s")
            time.sleep(POLL_S)

    def wait_executing(self, motion_id: str) -> dict:
        deadline = time.monotonic() + MOTION_BUDGET_S
        while True:
            rec = self.lookup(motion_id)
            _require(rec["phase"] == "ACTIVE", f"{motion_id} ended before it was seen executing: {_rec(rec)}")
            if rec["reason"] == "executing":
                return rec
            _require(time.monotonic() < deadline, f"{motion_id} not executing within {MOTION_BUDGET_S:.0f} s: "
                                                  f"{_rec(rec)}")
            time.sleep(POLL_S)

    def watch(self, seconds: float) -> List[Tuple[float, List[float]]]:
        """Joint positions from ``state`` every ``POLL_S`` for ``seconds``: ``[(t, q)]``."""
        out = []
        end = time.monotonic() + seconds
        while True:
            out.append((time.monotonic(), self.joints()))
            if time.monotonic() >= end:
                return out
            time.sleep(POLL_S)

    def require_armed(self) -> None:
        d = self.describe()
        _require(d["latched"] is False, "not run: the domain is latched (a step before left it so)")
        _require(d["control_epoch"] == str(self.epoch), f"not run: control_epoch {d['control_epoch']}, the suite "
                                                        f"holds {self.epoch}")

    def idle(self) -> None:
        """Wait (at most MOTION_BUDGET_S) until no record is ACTIVE, so a step never starts on what the one before
        left running."""
        deadline = time.monotonic() + MOTION_BUDGET_S
        while True:
            motions = self.state()["motions"]
            if not motions:
                return
            _require(time.monotonic() < deadline, f"not run: still ACTIVE: {[_rec(m) for m in motions]}")
            time.sleep(POLL_S)

    # -- fences

    def revoke(self) -> dict:
        self.stop_revision += 1
        params = {"binding": self.binding, "simulated": True, "operation_id": self._id("rv"),
                  "control_epoch": str(self.epoch), "kind": "revoke", "stop_revision": str(self.stop_revision)}
        ack = self.ok("revoke", params)
        _require(ack["request"] == params, f"revoke: FenceAck.request {ack['request']} is not the request {params}")
        _require(int(ack["fence_seq"]) == self.fence_seq + 1,
                 f"revoke: fence_seq {ack['fence_seq']}, expected {self.fence_seq + 1}")
        self.fence_seq = int(ack["fence_seq"])
        self.revoke_ack = ack
        return ack

    def evidence(self, fence: dict) -> Tuple[dict, float]:
        """Ask ``evidence`` after ``fence`` until it is positive (``STOP_PENDING`` meanwhile): ``(envelope, s)``."""
        params = {"binding": self.binding, "control_epoch": str(self.epoch), "after_fence_seq": fence["fence_seq"],
                  "window_ns": str(EVIDENCE_WINDOW_NS)}
        t0 = time.monotonic()
        while True:
            reply = self.ask("evidence", params)
            if reply["ok"]:
                break
            _require(reply["error"]["code"] == "STOP_PENDING",
                     f"evidence after fence {fence['fence_seq']}: {brief(reply)}, expected STOP_PENDING until positive")
            _require(time.monotonic() - t0 < EVIDENCE_WITHIN_S,
                     f"evidence after fence {fence['fence_seq']} still STOP_PENDING after {EVIDENCE_WITHIN_S:.0f} s")
            time.sleep(POLL_S)
        env = reply["value"]
        roles = env["roles"]
        system, joint = roles["system"], roles["joint_motion"]
        stop_id = f"arm-exec:f{fence['fence_seq']}:{self.binding['backend_instance'][:8]}"
        span = int(joint["window_end"]["value_ns"]) - int(joint["window_start"]["value_ns"])
        ranges = list(joint["joint_position_range_rad"].values())
        faults = []
        if env["fence"] != fence:
            faults.append("the envelope's fence is not the FenceAck")
        if system["stop_id"] != stop_id:
            faults.append(f"system.stop_id {system['stop_id']}, expected {stop_id}")
        if span < EVIDENCE_WINDOW_NS:
            faults.append(f"the joint window spans {span} ns, below the {EVIDENCE_WINDOW_NS} ns asked for")
        if sorted(joint["joint_position_range_rad"]) != sorted(self.names):
            faults.append(f"joint_position_range_rad has {sorted(joint['joint_position_range_rad'])}")
        if not all(r <= STILL_EPS for r in ranges):
            faults.append(f"the arm moved in the window: ranges {_rad(ranges)} rad (limit {STILL_EPS})")
        if ("gripper" in roles) != self.gripper:
            faults.append(f"gripper role {'present' if 'gripper' in roles else 'missing'} with resources "
                          f"{self.binding['resources']}")
        _require(not faults, f"evidence after fence {fence['fence_seq']}: " + "; ".join(faults))
        return env, time.monotonic() - t0

    def rearm_params(self, fence: dict, new_epoch: Optional[int] = None) -> dict:
        now = _now_ns()
        attempt = {"binding": self.binding, "simulated": True, "attempt_id": self._id("a"),
                   "expected_epoch": str(self.epoch), "new_epoch": str(new_epoch or self.epoch + 1),
                   "stop_revision": str(self.stop_revision), "reason": "conformance",
                   "D_adapter": str(now + REARM_D_NS[0]), "D_relay": str(now + REARM_D_NS[1]),
                   "D_provider": str(now + REARM_D_NS[2])}
        return {"attempt": attempt, "fence": fence}

    def rearm(self, fence: dict) -> dict:
        params = self.rearm_params(fence)
        result = self.ok("rearm", params)
        want = str(self.epoch + 1)
        _require(result["attempt_id"] == params["attempt"]["attempt_id"] and result["control_epoch"] == want,
                 f"rearm: {result}, expected attempt {params['attempt']['attempt_id']} and control_epoch {want}")
        self.epoch += 1
        return result

    def wait_health(self, n: int = 1) -> None:
        deadline = time.monotonic() + REPLY_TIMEOUT_S * 3
        while self.k.health_accepted() < n:
            _require(time.monotonic() < deadline, f"no health pulse accepted within {REPLY_TIMEOUT_S * 3:.0f} s: "
                                                  f"{self.k.faults() or 'no reply'}")
            time.sleep(0.01)

    def recover(self) -> str:
        """Health on, revoke, evidence until positive, rearm: the domain armed at the next epoch."""
        self.k.health_on(self.binding, True)
        self.wait_health(self.k.health_accepted() + 1)
        fence = self.revoke()
        _, took = self.evidence(fence)
        self.rearm(fence)
        d = self.describe()
        _require(d["latched"] is False and d["control_epoch"] == str(self.epoch),
                 f"after the rearm describe says latched {d['latched']}, control_epoch {d['control_epoch']}")
        return f"revoke (fence {fence['fence_seq']}), evidence positive after {took:.2f} s, rearm to epoch {self.epoch}"

    # -- 1 .. 12

    def s1_describe(self) -> str:
        d = self.describe()
        b = d["binding"]
        api = d["api_capabilities"] if isinstance(d["api_capabilities"], dict) else {}
        expected_caps = ["arm.motion/2", "arm.lease/2", "arm.fence/2", "arm.stop_evidence/2"] + (
            ["gripper.motion/2"] if self.gripper else [])
        resources = ["arm", "gripper"] if self.gripper else ["arm"]
        faults = []
        for key, want in (("protocol", PROTOCOL), ("simulated", True), ("ready", True), ("restart_required", False),
                          ("control_epoch", "1"), ("latched", True), ("capabilities", expected_caps)):
            if d[key] != want:
                faults.append(f"{key} {d[key]!r}, expected {want!r}")
        if b["resources"] != resources or api.get("resources") != resources:
            faults.append(f"binding.resources {b['resources']}, api resources {api.get('resources')}, expected "
                          f"{resources}")
        if b["backend_instance"] != api.get("instance_id"):
            faults.append(f"binding.backend_instance {b['backend_instance']} is not arm_api's instance_id "
                          f"{api.get('instance_id')}")
        if b["boot_id"] != self.host_boot_id:
            faults.append(f"binding.boot_id {b['boot_id']} is not this host's boot id {self.host_boot_id}")
        _require(not faults, "describe: " + "; ".join(faults))
        self.binding = b
        tolerance = (api.get("tolerances") or {}).get("arrival_tolerance")
        self.tolerance = float(tolerance) if isinstance(tolerance, (int, float)) else None
        self.c.request("describe", {}, token=self.c.token + "-wrong", generic=True)
        st = self.state()
        _require(st["joints"]["sample"] is not None and st["joints"]["sample"]["sampled_at"]["clock_domain"] ==
                 b["boot_id"], f"state.joints.sample {st['joints']['sample']!r}: expected a stamped sample of this boot")
        return (f"latched at epoch 1, ready, {len(d['capabilities'])} capabilities, binding of this host's boot; a wrong "
                f"token gets the generic BAD_REQUEST; state has a stamped joint sample")

    def s2_revoke_evidence(self) -> str:
        fence = self.revoke()
        again = self.ok("revoke", fence["request"], "the same revoke again")
        _require(again == fence, f"the same revoke again: {again}, expected the original FenceAck")
        env, took = self.evidence(fence)
        roles = env["roles"]
        return (f"revoke: fence {fence['fence_seq']} (a replay gets the same FenceAck); evidence STOP_PENDING until "
                f"positive after {took:.2f} s: stop {roles['system']['stop_id']} confirmed, {roles['joint_motion']['samples']} "
                f"joint samples, ranges {_rad(roles['joint_motion']['joint_position_range_rad'].values())} rad"
                f"{', gripper ' + roles['gripper']['state'] if 'gripper' in roles else ''}")

    def s3_rearm_health(self) -> str:
        _require(self.revoke_ack is not None, "not run: no revoke from step 2")
        now = _now_ns()
        beyond = {"binding": self.binding, "simulated": True, "sequence": str(self.k.next_health_sequence()),
                  "issued_at_ns": str(now), "valid_until_ns": str(now + self.health_ttl_ns + NS // 2)}
        self.err("health", beyond, "REFUSED", "HEALTH", "a pulse valid 0.5 s beyond --health-ttl-ns")
        self.k.health_on(self.binding, True)
        self.wait_health()
        params = self.rearm_params(self.revoke_ack)
        result = self.ok("rearm", params)
        _require(result["control_epoch"] == "2" and result["attempt_id"] == params["attempt"]["attempt_id"],
                 f"rearm: {result}, expected control_epoch 2")
        self.epoch = 2
        again = self.ok("rearm", params, "the same rearm again")
        _require(again == result, f"the same rearm again: {again}, expected the recorded result {result}")
        hold = max(2.0 * self.health_ttl_ns / NS, 1.0)
        before = self.k.health_accepted()
        time.sleep(hold)
        d = self.describe()
        _require(d["latched"] is False and d["control_epoch"] == "2",
                 f"{hold:.1f} s after the rearm describe says latched {d['latched']}, control_epoch "
                 f"{d['control_epoch']}")
        pulses = self.k.health_accepted() - before
        _require(pulses >= 2, f"only {pulses} health pulses accepted in {hold:.1f} s")
        return (f"a pulse beyond the TTL: REFUSED HEALTH; rearm to epoch 2 (replayed: the same result); armed for "
                f"{hold:.1f} s on {pulses} pulses")

    def _target_pose(self) -> Tuple[str, List[float]]:
        if self.pose is None:
            found = far_pose(self.joints(), self.chain)
            _require(found is not None, "the arm's chain names no pose")
            self.pose = found
        return self.pose

    def s4_plan_only(self) -> str:
        self.idle()
        self.require_armed()
        name, pose = self._target_pose()
        q0 = self.joints()
        _require(distance(pose, q0) > REACH_TOL, f"every named pose is where the arm is ({_rad(q0)}): nothing to plan")
        task, mid = self._id("task"), self._id("plan")
        rec = self.ok("dispatch", self.dispatch_params(named_motion(name, True, MOTION_BUDGET_S * NS), task, mid))
        self.renew(task, mid)
        _require(rec["phase"] in ("ACTIVE", "SUCCEEDED") and rec["plan_only"] is True, f"dispatch: {_rec(rec)}")
        rec, _ = self.wait_final(mid)
        self.k.forget(mid)
        tail = self.watch(STILL_TAIL_S)
        _require((rec["phase"], rec["executed"], rec["plan_only"]) == ("SUCCEEDED", False, True),
                 f"{_rec(rec)}, expected SUCCEEDED, executed false, plan_only true")
        _require("measured" not in rec and "plan" in rec, f"{_rec(rec)}: expected a plan and no measured")
        plan = rec["plan"]
        d = max_abs_diff(plan["final_joints"], dict(zip(self.names, pose)))
        _require(d <= PLAN_END_TOL_RAD, f"plan.final_joints {plan['final_joints']} are {d:.2e} rad from {name}")
        q = [q0] + [p for _, p in tail]
        _require(still(q), f"the arm moved during a plan-only motion: ranges {_rad(joint_ranges(q))} rad")
        return (f"arm_named {name} plan only: SUCCEEDED, executed false, no measured, plan of {plan['points']} points "
                f"ending {d:.1e} rad from the pose; the arm still")

    def s5_move_measured(self) -> str:
        self.idle()
        self.require_armed()
        name, pose = self._target_pose()
        task, mid = self._id("task"), self._id("move")
        sent = _now_ns()
        self.ok("dispatch", self.dispatch_params(named_motion(name, False, MOTION_BUDGET_S * NS), task, mid))
        self.renew(task, mid)
        rec, _ = self.wait_final(mid)
        self.k.forget(mid)
        _require((rec["phase"], rec["executed"], rec["plan_only"]) == ("SUCCEEDED", True, False),
                 f"{_rec(rec)}, expected SUCCEEDED, executed true")
        m = rec.get("measured")
        _require(isinstance(m, dict), f"{_rec(rec)}: no measured")
        faults = []
        if m["source_id"] != "arm_joint_state":
            faults.append(f"measured.source_id {m['source_id']}")
        if m["sampled_at"]["clock_domain"] != self.binding["boot_id"] or int(m["sampled_at"]["value_ns"]) < sent:
            faults.append(f"measured.sampled_at {m['sampled_at']} is not of this boot at or after the dispatch")
        if self.tolerance is not None and abs(m["tolerance_rad"] - self.tolerance) > 1e-12:
            faults.append(f"measured.tolerance_rad {m['tolerance_rad']}, capabilities say {self.tolerance}")
        err = max_abs_diff(m["positions"], rec["plan"]["final_joints"])
        if err > m["tolerance_rad"]:
            faults.append(f"measured.positions are {err:.4f} rad from plan.final_joints")
        q = self.joints()
        if distance(q, pose) > REACH_TOL:
            faults.append(f"the joints are {distance(q, pose):.4f} rad from {name} (limit {REACH_TOL})")
        _require(not faults, "; ".join(faults))
        self.moved = (task, mid)
        return (f"arm_named {name}: SUCCEEDED, executed, measured seq {m['seq']} {err:.4f} rad from the plan's end "
                f"(tolerance {m['tolerance_rad']})")

    def s6_gripper(self) -> Union[str, Check]:
        if not self.gripper:
            return Check(GRIPPER_STEP, "SKIP", "the adapter declares no gripper (end_effector)")
        self.idle()
        self.require_armed()
        task = self._id("task")
        mid = self._id("grip")
        rec = self.ok("dispatch", self.dispatch_params(gripper_motion(0.0, True, MOTION_BUDGET_S * NS), task, mid))
        _require((rec["phase"], rec["executed"], rec["plan_only"]) == ("SUCCEEDED", False, True)
                 and "measured" not in rec, f"plan-only gripper: {_rec(rec)}, expected SUCCEEDED at once, executed "
                                            f"false, no measured")
        mid = self._id("grip")
        sent = _now_ns()
        self.ok("dispatch", self.dispatch_params(gripper_motion(0.0, False, MOTION_BUDGET_S * NS), task, mid))
        self.renew(task, mid)
        rec, _ = self.wait_final(mid)
        self.k.forget(mid)
        _require((rec["phase"], rec["executed"]) == ("SUCCEEDED", True), f"{_rec(rec)}, expected SUCCEEDED, executed")
        m = rec.get("measured")
        _require(isinstance(m, dict) and m["outcome"] in ("reached", "blocked") and m["source_id"] == "arm_status",
                 f"measured {m!r}: expected reached or blocked from arm_status")
        _require(int(m["sampled_at"]["value_ns"]) >= sent, f"measured.sampled_at {m['sampled_at']} is before the "
                                                           f"dispatch")
        return (f"plan-only close: SUCCEEDED at once, not executed; close: SUCCEEDED {m['outcome']} at "
                f"{m['position']:.3f}, measured from arm_status seq {m['seq']}")

    def _retire_params(self, moved: Tuple[str, str]) -> dict:
        task, mid = moved
        return {"binding": self.binding, "simulated": True, "operation_id": self._id("rt"),
                "control_epoch": str(self.epoch), "kind": "retire", "task_id": task, "motion_id": mid}

    def _retire(self, params: dict) -> dict:
        ack = self.ok("retire", params)
        _require(ack["request"] == params and ack["receipt"]["resource"] == "arm" and int(ack["fence_seq"]) ==
                 self.fence_seq + 1, f"retire: {ack}")
        self.fence_seq = int(ack["fence_seq"])
        again = self.ok("retire", params, "the same retire again")
        _require(again == ack, f"the same retire again: {again}, expected the original FenceAck")
        return ack

    def s7_retire(self) -> str:
        self.idle()
        self.require_armed()
        motion, _ = self._far_motion(plan_only=True)
        task, mid = self._id("task"), self._id("plan")
        self.ok("dispatch", self.dispatch_params(motion, task, mid))
        self.renew(task, mid)
        rec, _ = self.wait_final(mid)
        self.k.forget(mid)
        _require((rec["phase"], rec["executed"], rec.get("plan_only")) == ("SUCCEEDED", False, True),
                 f"the plan-only far move: {_rec(rec)}, expected SUCCEEDED, executed false")
        ack = self._retire(self._retire_params((task, mid)))
        d = self.describe()
        _require(d["latched"] is False, "the domain is latched after a retire")
        self.err("evidence", {"binding": self.binding, "control_epoch": str(self.epoch),
                              "after_fence_seq": ack["fence_seq"], "window_ns": str(EVIDENCE_WINDOW_NS)},
                 "BACKEND_UNCONFIRMED", "NO_FENCE_STOP", "evidence after the retire of a plan-only motion")
        return (f"retire {mid} (task {task}, plan only): fence {ack['fence_seq']} with a retire receipt, replayed "
                f"unchanged; not latched; evidence after it: BACKEND_UNCONFIRMED NO_FENCE_STOP (nothing executed, "
                f"so no stop)")

    def s7a_settle_after_success(self) -> str:
        _require(self.moved is not None, "not run: no motion from step 5 to retire")
        self.idle()
        self.require_armed()
        task, mid = self.moved
        ended = self.lookup(mid)
        _require((ended["phase"], ended["executed"]) == ("SUCCEEDED", True) and "measured" in ended,
                 f"not run: {_rec(ended)}, expected step 5's SUCCEEDED with its measured")
        t0 = time.monotonic()
        ack = self._retire(self._retire_params(self.moved))
        env, _ = self.evidence(ack)
        settled = time.monotonic() - t0
        d = self.describe()
        _require(d["latched"] is False and d["control_epoch"] == str(self.epoch),
                 f"after the settle stop: latched {d['latched']}, control_epoch {d['control_epoch']} (expected not "
                 f"latched, {self.epoch})")
        last = self.lookup(mid)
        _require(last == ended, f"the record changed after the retire: {_rec(ended)} -> {_rec(last)}")
        return (f"retire {mid} (task {task}, SUCCEEDED, executed): fence {ack['fence_seq']} with its settle stop "
                f"{env['roles']['system']['stop_id']}; evidence positive {settled:.2f} s after the retire, no "
                f"revoke; record unchanged with its measured; not latched, control_epoch {self.epoch}")

    def _far_motion(self, plan_only: bool = False, budget_ns: int = MOTION_BUDGET_S * NS,
                    valid_until: Optional[dict] = None) -> Tuple[dict, List[float]]:
        target = far_joints(self.joints(), self.chain)
        return joints_motion(self.names, target, plan_only, budget_ns, valid_until), target

    def _watch_stopped(self, motion_id: str, ended: dict, target: List[float]) -> str:
        samples = self.watch(WATCH_S)
        last = self.lookup(motion_id)
        _require(last == ended, f"the record changed after it ended: {_rec(ended)} -> {_rec(last)}")
        tail = [q for t, q in samples if t >= samples[-1][0] - STILL_TAIL_S]
        _require(len(tail) >= 2 and still(tail), f"the arm moved after the stop: ranges {_rad(joint_ranges(tail))} rad")
        d = distance(tail[-1], target)
        _require(d > REACH_TOL, f"the arm is at the target ({d:.4f} rad from it): it was not stopped mid-move")
        return f"unchanged and still for {WATCH_S} s, {d:.3f} rad short of the target"

    def s8_cancel(self) -> str:
        self.idle()
        self.require_armed()
        motion, target = self._far_motion()
        task, mid = self._id("task"), self._id("cancel")
        self.ok("dispatch", self.dispatch_params(motion, task, mid))
        self.renew(task, mid)
        self.wait_executing(mid)
        time.sleep(EXECUTING_LEAD_S)
        rec = self.ok("cancel", {"binding": self.binding, "control_epoch": str(self.epoch), "task_id": task,
                                 "motion_id": mid})
        self.k.forget(mid)
        _require((rec["phase"], rec["reason"], rec["executed"]) == ("CANCELED", "user", True),
                 f"cancel: {_rec(rec)}, expected CANCELED user, executed true")
        watched = self._watch_stopped(mid, rec, target)
        _require(self.describe()["latched"] is False, "the domain is latched after a cancel")
        return f"cancel {EXECUTING_LEAD_S} s into execution: CANCELED user; {watched}; not latched"

    def s9_lease_lapse(self) -> str:
        self.idle()
        self.require_armed()
        motion, target = self._far_motion()
        task = self._id("task")
        refused = self._id("lease")
        self.err("dispatch", self.dispatch_params(motion, task, refused, self.lease_ttl_ns + NS // 2), "REFUSED",
                 "LEASE", "a lease 0.5 s beyond --lease-ttl-ns")
        self.err("lookup", {"motion_id": refused}, "NOT_FOUND", what=f"lookup {refused}")
        ttl = min(self.lease_ttl_ns, int(LEASE_LAPSE_S * NS))
        mid = self._id("lease")
        params = self.dispatch_params(motion, task, mid, ttl)
        until = int(params["lease"]["valid_until_ns"])
        self.ok("dispatch", params)
        rec, seen = self.wait_final(mid)
        _require((rec["phase"], rec["reason"]) == ("ABORTED", "lease_expired"),
                 f"{_rec(rec)}, expected ABORTED lease_expired")
        _require(seen >= until, f"ABORTED {(until - seen) / NS:.3f} s before the lease's valid_until")
        _require(seen <= until + LAPSE_SLACK_S * NS, f"ABORTED {(seen - until) / NS:.3f} s after the lease's "
                                                     f"valid_until (limit {LAPSE_SLACK_S} s)")
        watched = self._watch_stopped(mid, rec, target)
        _require(self.describe()["latched"] is False, "the domain is latched after a lease lapse")
        return (f"a lease beyond the TTL: REFUSED LEASE; a {ttl / NS:.2f} s lease not renewed: ABORTED lease_expired "
                f"{(seen - until) / NS:.2f} s after it lapsed; {watched}; not latched")

    def s9a_deadline_budget(self) -> str:
        self.idle()
        self.require_armed()
        motion, target = self._far_motion(plan_only=True)
        task, probe = self._id("task"), self._id("probe")
        probe_sent = _now_ns()
        self.ok("dispatch", self.dispatch_params(motion, task, probe))
        self.renew(task, probe)
        rec, probe_seen = self.wait_final(probe)
        self.k.forget(probe)
        _require(rec["phase"] == "SUCCEEDED" and "plan" in rec, f"the plan-only probe: {_rec(rec)}")
        duration = float(rec["plan"]["duration_s"])
        # headroom: the probe's planning time on this host now (it ends at most POLL_S before it is seen), so the
        # deadline cuts the move while it executes, not while it is still planning
        planning = max(0, probe_seen - probe_sent)
        budget = planning + max(MIN_BUDGET_NS, int(duration * NS * BUDGET_FRACTION))
        ttl = min(self.lease_ttl_ns, max(MIN_LEASE_NS, budget // 2))
        motion = dict(motion, plan_only=False, budget_ns=str(budget))
        mid = self._id("budget")
        params = self.dispatch_params(motion, task, mid, ttl)
        first_until = int(params["lease"]["valid_until_ns"])
        sent = _now_ns()
        self.ok("dispatch", params)
        replied = _now_ns()
        self.renew(task, mid, ttl, ttl / NS / 3)
        rec, seen = self.wait_final(mid)
        self.k.forget(mid)
        renewed = self.k.renewed(mid)
        _require((rec["phase"], rec["reason"]) == ("ABORTED", "deadline"),
                 f"{_rec(rec)} (budget {budget / NS:.2f} s, the plan {duration:.2f} s, lease {ttl / NS:.2f} s renewed "
                 f"{len(renewed)} times), expected ABORTED deadline")
        _require(rec["executed"] is True,
                 f"{_rec(rec)}: the deadline cut the motion before it executed (budget {budget / NS:.2f} s, of it "
                 f"{planning / NS:.2f} s for planning as the probe took): a running move's stop is not shown")
        _require(seen >= sent + budget, f"ABORTED {(sent + budget - seen) / NS:.3f} s before the budget ran out")
        _require(seen <= replied + budget + LAPSE_SLACK_S * NS,
                 f"ABORTED {(seen - replied - budget) / NS:.3f} s after the budget ran out (limit {LAPSE_SLACK_S} s)")
        newest = max((u for _, u in renewed), default=first_until)
        _require(renewed and newest > first_until and newest >= sent + budget,
                 f"the lease was not kept alive past the deadline: {len(renewed)} renewals, newest valid until "
                 f"{(newest - sent) / NS:.3f} s after the dispatch")
        watched = self._watch_stopped(mid, rec, target)
        return (f"budget {budget / NS:.2f} s ({planning / NS:.2f} s planning headroom) for a move planned at "
                f"{duration:.2f} s, lease {ttl / NS:.2f} s renewed {len(renewed)} times: ABORTED deadline, executed, "
                f"{(seen - sent) / NS:.2f} s after the dispatch; {watched}")

    def s9b_deadline_past(self) -> str:
        self.idle()
        self.require_armed()
        past = {"value_ns": str(_now_ns() - PAST_NS), "uncertainty_ns": "0", "clock_domain": self.binding["boot_id"]}
        motion, _ = self._far_motion(valid_until=past)
        mid = self._id("past")
        self.err("dispatch", self.dispatch_params(motion, self._id("task"), mid), "REFUSED", "DEADLINE",
                 "a dispatch whose valid_until has passed")
        self.err("lookup", {"motion_id": mid}, "NOT_FOUND", what=f"lookup {mid}")
        return f"valid_until {PAST_NS / 1e6:.0f} ms in the past: REFUSED DEADLINE, nothing recorded"

    def s10_health_lapse(self) -> str:
        self.idle()
        self.require_armed()
        last = self.k.health_off()
        _require(last > 0, "no health pulse was accepted before the lapse")
        deadline = last + int(LAPSE_SLACK_S * NS)
        while True:
            d = self.describe()
            seen = _now_ns()
            if d["latched"]:
                break
            _require(seen < deadline, f"not latched {LAPSE_SLACK_S} s after the last pulse's valid_until")
            time.sleep(POLL_S)
        _require(seen >= last, f"latched {(last - seen) / NS:.3f} s before the last pulse's valid_until")
        name, _ = self._target_pose()
        self.err("dispatch", self.dispatch_params(named_motion(name, True, MOTION_BUDGET_S * NS), self._id("task"),
                                                  self._id("latched")), "REFUSED", "LATCHED", "dispatch while latched")
        self.err("rearm", self.rearm_params(self.revoke_ack), "REFUSED", "REVOKE_REQUIRED",
                 f"rearm with the stale fence {self.revoke_ack['fence_seq']}")
        stale = self.revoke_ack["fence_seq"]
        recovered = self.recover()
        return (f"pulses stopped: latched {(seen - last) / NS:.2f} s after the last valid_until; dispatch REFUSED "
                f"LATCHED; rearm with fence {stale}: REFUSED REVOKE_REQUIRED; then {recovered}")

    def s11_operator_motion(self) -> str:
        self.require_armed()
        name, _ = self._target_pose()
        tries = [("move_named", lambda: self.op.move_named(name, motion_id=self._id("op")))]
        if self.gripper:
            tries.append(("gripper_close", lambda: self.op.gripper_close(motion_id=self._id("op"))))
        faults = []
        for verb, call in tries:
            r = call()
            if (r.get("result"), r.get("reason")) != ("not_allowed", MANAGED_REASON):
                faults.append(f"{verb} on the operator port: {r.get('result')} {r.get('reason') or ''}, expected "
                              f"not_allowed ({MANAGED_REASON})")
        commands = self.op.capabilities().get("commands") or {}
        listed = [v for v in GATED_CMDS if v in commands]
        if any(commands[v].get("ports") != [] for v in listed):
            faults.append(f"capabilities.commands ports: {({v: commands[v].get('ports') for v in listed})}, "
                          f"expected [] for every motion verb")
        if self.state()["motions"]:
            faults.append("a motion is ACTIVE after the refused operator verbs")
        _require(not faults, "; ".join(faults))
        return (f"{', '.join(v for v, _ in tries)} on the operator port: not_allowed ({MANAGED_REASON}); "
                f"{len(listed)} motion verbs listed with ports []")

    def s12_operator_estop(self) -> str:
        self.idle()
        self.require_armed()
        motion, _ = self._far_motion()
        task, mid = self._id("task"), self._id("estop")
        self.ok("dispatch", self.dispatch_params(motion, task, mid))
        self.renew(task, mid)
        self.wait_executing(mid)
        time.sleep(EXECUTING_LEAD_S)
        t0 = time.monotonic()
        r = self.op.estop(reason=ESTOP_REASON)
        _require(r.get("result") == "ok", f"estop on the operator port: {r.get('result')} {r.get('reason') or ''}")
        while True:
            rec, latched = self.lookup(mid), self.describe()["latched"]
            if rec["phase"] != "ACTIVE" and latched:
                break
            _require(time.monotonic() - t0 < ESTOP_WITHIN_S,
                     f"{ESTOP_WITHIN_S} s after the estop: {_rec(rec)}, describe latched {latched}")
            time.sleep(POLL_S)
        t_latched = time.monotonic() - t0
        self.k.forget(mid)
        _require((rec["phase"], rec["reason"]) == ("CANCELED", "estop"), f"{_rec(rec)}, expected CANCELED estop")
        name, _ = self._target_pose()
        self.err("dispatch", self.dispatch_params(named_motion(name, True, MOTION_BUDGET_S * NS), self._id("task"),
                                                  self._id("latched")), "REFUSED", "LATCHED",
                 "dispatch while the operator's estop holds")
        self.err("rearm", self.rearm_params(self.revoke_ack), "ESTOP_ACTIVE",
                 what="rearm while the operator's estop holds")
        r = self.op.release()
        _require(r.get("result") == "ok", f"release on the operator port: {r.get('result')} {r.get('reason') or ''}")
        t1 = time.monotonic()
        while (self.op.status().get("gate") or {}).get("latched") is not False:
            _require(time.monotonic() - t1 < RELEASE_WITHIN_S,
                     f"the gate is still latched {RELEASE_WITHIN_S} s after the release")
            time.sleep(POLL_S)
        time.sleep(SETTLE_S)
        stale = self.revoke_ack["fence_seq"]
        self.err("rearm", self.rearm_params(self.revoke_ack), "REFUSED", "REVOKE_REQUIRED",
                 f"rearm with fence {stale} after the release")
        recovered = self.recover()
        return (f"estop {EXECUTING_LEAD_S} s into a move: CANCELED estop and latched within {t_latched:.2f} s; "
                f"dispatch REFUSED LATCHED and rearm ESTOP_ACTIVE while it holds; after the release, rearm with fence "
                f"{stale}: REFUSED REVOKE_REQUIRED; then {recovered}")


def _rec(rec) -> str:
    if not isinstance(rec, dict):
        return repr(rec)
    return f"{rec.get('motion_id')} {rec.get('phase')} {rec.get('reason')} executed {rec.get('executed')}"


def _attempt(check_id: str, fn: Callable[[], Union[str, Check]], keeper: Keeper) -> Check:
    """Run one step: its PASS detail (or its own Check), or FAIL with why; a keeper fault during it fails it too."""
    try:
        got = fn()
        check = got if isinstance(got, Check) else Check(check_id, "PASS", got)
    except _Fail as exc:
        check = Check(check_id, "FAIL", str(exc))
    except ExecError as exc:
        check = Check(check_id, "FAIL", str(exc))
    except ReplyError as exc:
        check = Check(check_id, "FAIL", f"a reply is not valid: {exc}")
    except ArmApiError as exc:
        check = Check(check_id, "FAIL", f"operator port: {exc}")
    except Exception as exc:  # noqa: BLE001 - a malformed reply fails this step; the next ones still run
        check = Check(check_id, "FAIL", f"unexpected: {type(exc).__name__}: {exc}")
    faults = keeper.take_faults()
    if faults and check.status != "FAIL":
        check = Check(check_id, "FAIL", "; ".join(faults[:5]))
    elif faults:
        check = Check(check_id, "FAIL", f"{check.detail}; " + "; ".join(faults[:5]))
    return check


def steps(run: _Run) -> List[Tuple[str, Callable[[], Union[str, Check]]]]:
    """The steps of ``run`` in the order of ``checks.STEPS``."""
    fns = (run.s1_describe, run.s2_revoke_evidence, run.s3_rearm_health, run.s4_plan_only, run.s5_move_measured,
           run.s6_gripper, run.s7_retire,
           run.s7a_settle_after_success, run.s8_cancel, run.s9_lease_lapse, run.s9a_deadline_budget,
           run.s9b_deadline_past, run.s10_health_lapse, run.s11_operator_motion, run.s12_operator_estop)
    return list(zip(STEP_IDS, fns))


# ------------------------------------------------------------------ boot and warm-up

def boot(client: ExecClient, proc, budget: float = BOOT_BUDGET_S) -> Tuple[Optional[dict], str]:
    """Wait until ``describe`` answers ``ready``: ``(describe, what happened)`` or ``(None, why not)``."""
    t0 = time.monotonic()
    last = "no reply yet"
    while time.monotonic() - t0 < budget:
        if proc is not None and proc.poll() is not None:
            return None, f"dora run exited ({proc.returncode}) before arm_command was up ({last})"
        try:
            reply = client.request("describe", {})
            if reply["ok"] and reply["value"]["ready"] is True:
                return reply["value"], f"arm_command up after {time.monotonic() - t0:.0f} s"
            last = f"describe: {brief(reply)}, ready {reply['value']['ready'] if reply['ok'] else None}"
        except (ExecError, ReplyError) as exc:
            last = str(exc)
        time.sleep(0.2)
    return None, f"arm_command was not ready within {budget:.0f} s ({last})"


class WarmUpError(Exception):
    """A warm-up step failed; the message says which and why."""


def warm_up(port: int, timeout: float = WARM_UP_TIMEOUT_S) -> str:
    """The operator port's ``stop``, ``estop`` and ``release`` once each, untimed, each waited for (at most
    ``MOTION_BUDGET_S``) until the gate shows it; the domain is latched from start, so this changes nothing for
    arm-exec/2. What was done; ``WarmUpError`` when a step fails."""
    op = ArmClient(port, timeout=timeout)

    def gate() -> dict:
        return op.status().get("gate") or {}

    def wait(pred: Callable[[dict], bool], what: str) -> None:
        deadline = time.monotonic() + MOTION_BUDGET_S
        while not pred(gate()):
            if time.monotonic() >= deadline:
                raise WarmUpError(f"{what} not seen within {MOTION_BUDGET_S:.0f} s: gate {gate()}")
            time.sleep(POLL_S)

    try:
        before = gate().get("stop")
        for cmd, pred, what in (
                ("stop", lambda g: isinstance(g.get("stop"), dict) and g["stop"] != before
                 and g["stop"].get("state") in ("confirmed", "failed"), "the stop answered"),
                ("estop", lambda g: g.get("latched") is True, "gate.latched"),
                ("release", lambda g: g.get("latched") is False, "the gate unlatched")):
            r = op.request(cmd, **({"reason": ESTOP_REASON} if cmd == "estop" else {}))
            if r.get("result") != "ok":
                raise WarmUpError(f"{cmd}: {r.get('result')} {r.get('reason') or ''}")
            wait(pred, what)
    except ArmApiError as exc:
        raise WarmUpError(str(exc)) from None
    time.sleep(SETTLE_S)
    return "stop, estop, release"


# ------------------------------------------------------------------ the run

def run_arm_exec(packages: Sequence[Union[Path, Package]], arm: str, workspace: Path, work: Path,
                 port: Optional[int], operator_port: Optional[int], health_ttl_ns: int, lease_ttl_ns: int,
                 log: Callable[[str], None] = print) -> dict:
    """Run the steps on the arm's fake adapter; returns the report (also ``<work>/arm_exec/report.json``):
    ``{arm, adapter, flow, render_id, ports{arm_exec, operator}, config (without the token), runs[{flow, adapter,
    exit_code, stopped, tracebacks, dora_log}], checks[{id, status, detail}]}``. ``UsageError``: the packages do not
    load, the arm is not in them, the ports are equal, or dora is not found."""
    try:
        loaded = with_arm_command(packages)
    except (PackageError, DescriptionError, OSError) as exc:
        raise UsageError(f"the packages did not load: {str(exc).splitlines()[0]}") from None
    if not any(arm in p.provides_arms for p in loaded):
        raise UsageError(f"arm {arm!r} is not provided by the packages {[p.name for p in loaded]}")
    if port is not None and port == operator_port:
        raise UsageError(f"the arm-exec/2 and the operator port are both {port}; they must differ")
    workspace = Path(workspace).resolve()
    out_dir = Path(work).resolve() / "arm_exec"
    report: dict = {"arm": arm, "adapter": None, "flow": None, "render_id": None, "ports": {}, "config": None,
                    "runs": [], "checks": []}
    found = find_fake(loaded, arm)
    if found is None:
        why = f"arm {arm!r} declares no fake adapter (kind: fake); the steps run on one"
        report["checks"] = [Check(i, "SKIP", why).as_dict() for i in STEP_IDS]
        write_report(out_dir, report)
        return report
    denv = dora_env()
    dora = find_dora(denv)
    if dora is None:
        raise UsageError("dora not found (put the dora CLI on PATH or in this interpreter's environment)")
    pkg, adapter = found
    chain = commandable_chain(pkg.arm(arm))
    exec_port = port if port is not None else free_udp_port()
    op_port = operator_port if operator_port is not None else _free_port_except(exec_port)
    resources = ["arm", "gripper"] if adapter.end_effector is not None else ["arm"]
    token = secrets.token_hex(16)
    config = exec_config(exec_port, token, arm, resources, health_ttl_ns, lease_ttl_ns)
    name = f"arm_exec_{arm}"
    report.update(adapter=adapter.name, flow=name, ports={"arm_exec": exec_port, "operator": op_port},
                  config={k: v for k, v in config.items() if k != "token"})
    config_path = write_exec_config(out_dir / "arm_exec_config.json", config)
    try:
        report["checks"] = [c.as_dict() for c in _run_flow(report, loaded, adapter.name, chain, config, config_path,
                                                            workspace, out_dir, dora, denv, op_port, log)]
    finally:
        config_path.unlink(missing_ok=True)
    write_report(out_dir, report)
    return report


def _run_flow(report: dict, loaded: List[Package], adapter_name: str, chain: Chain, config: dict, config_path: Path,
              workspace: Path, out_dir: Path, dora: str, denv: Dict[str, str], op_port: int,
              log: Callable[[str], None]) -> List[Check]:
    name = report["flow"]
    try:
        rendered = render_arm_exec(loaded, adapter_name, workspace, op_port, config_path, name)
    except (RenderError, PackageError, DescriptionError, OSError) as exc:
        reason = f"not run: the flow did not render: {exc}".replace("\n", " ")
        return [Check(i, "FAIL", reason) for i in STEP_IDS]
    yml = write_rendered(rendered, workspace)
    report["render_id"] = rendered.render_id
    log_path = out_dir / f"{name}.dora.log"
    log(f"  arm_exec: running {yml} ({adapter_name}; arm-exec/2 port {config['port']}, operator port {op_port}, "
        f"health_max_ttl_ns {config['health_max_ttl_ns']}, lease_max_ttl_ns {config['lease_max_ttl_ns']})")
    schema = load_schema(SCHEMA_PATH)
    t0 = time.monotonic()
    proc = start_dataflow(dora, yml, log_path, denv)
    client = ExecClient(config["port"], config["token"], schema)
    keeper = Keeper(config["port"], config["token"], schema, int(config["health_max_ttl_ns"]))
    try:
        described, why = boot(client, proc)
        log(f"  arm_exec: {why}")
        if described is not None:
            try:
                t_warm = time.monotonic()
                done = warm_up(op_port)
                log(f"  arm_exec: warm-up done in {time.monotonic() - t_warm:.1f} s ({done})")
            except WarmUpError as exc:
                described, why = None, f"warm-up: {exc}"
                log(f"  arm_exec: {why}")
        if described is None:
            return [Check(i, "FAIL", f"not run: {why}") for i in STEP_IDS]
        keeper.start()
        run = _Run(client, keeper, ArmClient(op_port, timeout=REPLY_TIMEOUT_S), chain, config, host_boot_id())
        checks = []
        for check_id, fn in steps(run):
            check = _attempt(check_id, fn, keeper)
            log(f"  arm_exec: {check.id} {check.status} ({time.monotonic() - t0:.0f} s)")
            checks.append(check)
        return checks
    finally:
        keeper.close()
        client.close()
        ended = stop_dataflow(proc)
        text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        report["runs"].append({"flow": name, "adapter": adapter_name, **ended, "tracebacks": text.count(TRACEBACK),
                               "dora_log": str(log_path)})
        log(f"  arm_exec: dora run ended ({ended['stopped']}, exit {ended['exit_code']}, "
            f"{time.monotonic() - t0:.0f} s, {text.count(TRACEBACK)} tracebacks in the log)")
