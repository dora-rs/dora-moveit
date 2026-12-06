"""arm_api on a running arm: ``dora-moveit-check arm-api`` (docs/CONFORMANCE.md, docs/ARM_API.md).

``run_arm_api(packages, arm, workspace, work)`` runs two dataflows, one after the other, each the arm's adapter
with the core backbone and the ``arm_command`` app (``builtin:arm_command``, added when the packages do not
include it), and drives the app over its UDP ports as a client would:

- the motion run, on the arm's sim adapter (``find_sim``, the one L2 uses), with both ports on: the checks in
  ``checks.MOTION_IDS``, in order, each on the arm as the one before left it;
- the fake run, on a fake adapter (``find_fake``) with ``ARM_API_APP_PORT=off``: ``checks.FAKE_IDS``, every
  request on the operator port.

The ports are free loopback ports picked here (bind port 0) unless given. The operator port is the same in both
runs; the fake run's ``off_port`` is the motion run's app port, so nothing is bound there. An id is SKIP with the
reason when its adapter is missing; when a dataflow does not come up, every id of that run FAILs ``not run: ...``.

Before the checks of a run, the suite exercises each of the app's paths once, untimed (``warm_up_motion``,
``warm_up_gripper``): the first message on each output after start can take about a second longer. A warm-up that
fails makes every id of its run FAIL ``not run: warm-up: ...``.

Flows go to ``<workspace>/flows/arm_api_<arm>/`` and ``<workspace>/flows/arm_api_fake_<arm>/``; the report
(``report.json``) and one dora log per flow go to ``<work>/arm_api/``. Every motion the suite starts has its own
readable ``motion_id`` (``aa-<check>-<n>``, ``aa-warm-<n>`` in the warm-up), so a record and the dora log can be
matched.
"""

from __future__ import annotations

import itertools
import json
import secrets
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

from dora_moveit.arm_api import APP_PORT_ENV, OPERATOR_PORT_ENV
from dora_moveit.arm_api.capabilities import commandable_chain
from dora_moveit.conformance._dora_guard import guarded, pdeathsig_preexec
from dora_moveit.conformance.arm_api.checks import (
    API_TIMEOUT_S,
    BOOT_BUDGET_S,
    CANCEL_WITHIN_S,
    CONFIRM_WITHIN_S,
    ESTOP_WITHIN_S,
    EXECUTING_LEAD_S,
    FAKE_IDS,
    LATCHED_WATCH_S,
    MOTION_BUDGET_S,
    MOTION_IDS,
    PLAN_END_TOL_RAD,
    PLAN_WATCH_S,
    POLL_S,
    REACH_TOL,
    RELEASE_WITHIN_S,
    STILL_EPS,
    STILL_TAIL_S,
    WARM_UP_TIMEOUT_S,
    WATCH_S,
    distance,
    far_target,
    joint_ranges,
    judge_capabilities,
    judge_status,
    still,
)
from dora_moveit.conformance.arm_check.report import Check, write_report
from dora_moveit.conformance.arm_l1.run import TERM_GRACE_S, UsageError, _signal_group, _wait, dora_env, find_dora
from dora_moveit.conformance.arm_l2.suite import STOP_WAIT_S, TRACEBACK, find_sim
from dora_moveit.description.arm import ArmDescription, Chain, DescriptionError
from dora_moveit.description.package import BUILTIN_PACKAGES, Adapter, Package, PackageError, load_package
from dora_moveit.render.render import FlowRequest, Rendered, RenderError, render_flow, write_rendered
from dora_moveit.tools.arm_client import TERMINAL, ArmApiError, ArmClient

APP_NAME = "arm_command"
GRIPPER_IDS = ("arm_api.gripper", "arm_api.gripper_busy")
ESTOP_REASON = "conformance"

_MOTION_NUMBERS = itertools.count(1)
_PAIR_PREFIX = f"p{secrets.token_hex(3)}"  # request_pair ids: a random prefix per process, as the client does
_PAIR_NUMBERS = itertools.count(1)


# ------------------------------------------------------------------ packages, ports, flows

def _load(packages: Sequence[Union[Path, Package]]) -> List[Package]:
    return [p if isinstance(p, Package) else load_package(Path(p)) for p in packages]


def with_arm_command(packages: Sequence[Union[Path, Package]]) -> List[Package]:
    """The packages, loaded, with ``builtin:arm_command`` appended when none of them is it."""
    loaded = _load(packages)
    builtin = Path(BUILTIN_PACKAGES[APP_NAME]).resolve()
    if not any(p.root == builtin for p in loaded):
        loaded.append(load_package(builtin))
    return loaded


def find_fake(packages: Sequence[Package], arm: str) -> Optional[Tuple[Package, Adapter]]:
    """The arm's first ``kind: fake`` adapter that declares an end effector, else its first ``kind: fake``
    adapter (package order, then manifest order), else None."""
    fakes = [(p, a) for p in packages for a in p.adapters.values() if a.arm == arm and a.kind == "fake"]
    for found in fakes:
        if found[1].end_effector is not None:
            return found
    return fakes[0] if fakes else None


def free_udp_port() -> int:
    """A loopback UDP port that was free a moment ago (bound to port 0, then closed)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
    finally:
        sock.close()


def _free_port_except(taken: int) -> int:
    while True:
        port = free_udp_port()
        if port != taken:
            return port


def render_arm_api(packages: Sequence[Union[Path, Package]], adapter_name: str, workspace: Path,
                   operator_port: int, app_port: Optional[int], name: str) -> Rendered:
    """The flow ``name``: adapter ``adapter_name``, the backbone and ``arm_command`` on the given ports
    (``app_port`` None: ``ARM_API_APP_PORT=off``). ``RenderError`` when it cannot be rendered."""
    req = FlowRequest(adapter=adapter_name, app=APP_NAME, name=name,
                      set={OPERATOR_PORT_ENV: str(operator_port),
                           APP_PORT_ENV: "off" if app_port is None else str(app_port)})
    return render_flow(with_arm_command(packages), req, Path(workspace))


def start_dataflow(dora: str, yml: Path, log_path: Path, denv: Dict[str, str]) -> subprocess.Popen:
    """``dora run yml`` under the single-SIGINT guard, in its own session, output to ``log_path``."""
    with Path(log_path).open("w", encoding="utf-8") as log:
        return subprocess.Popen(guarded([dora, "run", str(yml)]), cwd=Path(yml).parent, env=denv,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, preexec_fn=pdeathsig_preexec())


def stop_dataflow(proc: subprocess.Popen) -> dict:
    """Stop the dataflow as Ctrl-C would (one SIGINT), then as ``arm_l2/suite.py`` does: SIGTERM to its group
    after ``STOP_WAIT_S``, SIGKILL ``TERM_GRACE_S`` later. ``{exit_code, stopped}`` (self, interrupt or kill)."""
    stopped = "self"
    if proc.poll() is None:
        stopped = "interrupt"
        proc.send_signal(signal.SIGINT)
        if not _wait(proc, STOP_WAIT_S):
            stopped = "kill"
            _signal_group(proc, signal.SIGTERM)
            if not _wait(proc, TERM_GRACE_S):
                _signal_group(proc, signal.SIGKILL)
                proc.wait()
    return {"exit_code": proc.returncode, "stopped": stopped}


# ------------------------------------------------------------------ talking to arm_command

def motion_id(check_id: str) -> str:
    """A unique, readable motion id for a motion the suite starts: ``aa-<check>-<n>``."""
    return f"aa-{check_id.split('.', 1)[1]}-{next(_MOTION_NUMBERS)}"


WARM_UP = "arm_api.warm"  # motion ids aa-warm-<n>; not a check id


def request_pair(port: int, first: Tuple[str, dict], second: Tuple[str, dict], timeout: float = API_TIMEOUT_S,
                 host: str = "127.0.0.1") -> Tuple[dict, dict]:
    """Send two requests ``(cmd, fields)`` from one loopback socket back to back, before reading anything, so they
    arrive in order and are answered in one go; then collect both replies by id within ``timeout``.
    ``ArmApiError`` when a reply is missing."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("127.0.0.1", 0))
        ids = []
        for cmd, fields in (first, second):
            rid = f"{_PAIR_PREFIX}-{next(_PAIR_NUMBERS)}"
            ids.append(rid)
            sock.sendto(json.dumps({"cmd": cmd, "id": rid, **fields}).encode("utf-8"), (host, port))
        replies: Dict[str, dict] = {}
        deadline = time.monotonic() + timeout
        while len(replies) < 2:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            sock.settimeout(remaining)
            try:
                data = sock.recv(65536)
            except socket.timeout:
                break
            except OSError:  # e.g. connection refused: nothing listens there
                break
            try:
                reply = json.loads(data.decode("utf-8"))
            except ValueError:
                continue
            if isinstance(reply, dict) and reply.get("id") in ids:
                replies[reply["id"]] = reply
    finally:
        sock.close()
    for (cmd, _), rid in zip((first, second), ids):
        if rid not in replies:
            raise ArmApiError(f"no reply to {cmd} from {host}:{port} within {timeout} s (sent with another request "
                              f"from one socket)")
    return replies[ids[0]], replies[ids[1]]


def boot(op: ArmClient, proc: Optional[subprocess.Popen], budget: float = BOOT_BUDGET_S
         ) -> Tuple[Optional[dict], str]:
    """Wait until ``capabilities`` answers on the operator port and ``status`` has fresh joints and gate.
    ``(capabilities, what happened)``, or ``(None, why not)`` after ``budget`` s or when ``dora run`` exits."""
    t0 = time.monotonic()
    last = "no reply yet"
    while time.monotonic() - t0 < budget:
        if proc is not None and proc.poll() is not None:
            return None, f"dora run exited ({proc.returncode}) before arm_command was up ({last})"
        try:
            caps = op.capabilities()
            stale = op.status().get("stale")
            if isinstance(stale, list) and "joints" not in stale and "gate" not in stale:
                return caps, f"arm_command up after {time.monotonic() - t0:.0f} s"
            last = f"status lists {stale} as stale"
        except ArmApiError as exc:
            last = str(exc)
        time.sleep(POLL_S)
    return None, f"arm_command was not up within {budget:.0f} s ({last})"


class _Fail(Exception):
    """A check's own condition failed; the message is the FAIL detail."""


def _require(ok: bool, detail: str) -> None:
    if not ok:
        raise _Fail(detail)


def _attempt(check_id: str, fn: Callable[[], Union[str, Check]]) -> Check:
    """Run one check: its PASS detail (or its own Check), or FAIL with why."""
    try:
        got = fn()
        return got if isinstance(got, Check) else Check(check_id, "PASS", got)
    except _Fail as exc:
        return Check(check_id, "FAIL", str(exc))
    except ArmApiError as exc:
        text = str(exc)
        return Check(check_id, "FAIL", text if text.startswith("no reply") else f"no usable reply: {text}")
    except Exception as exc:  # noqa: BLE001 - a malformed reply fails this check; the next ones still run
        return Check(check_id, "FAIL", f"unexpected reply: {type(exc).__name__}: {exc}")


def _ok(reply: dict, what: str) -> dict:
    _require(reply.get("result") == "ok", f"{what}: {reply.get('result')} {reply.get('reason') or ''}".rstrip())
    return reply


def _brief(rec) -> str:
    if not isinstance(rec, dict):
        return repr(rec)
    return (f"{rec.get('motion_id')} {rec.get('state')} {rec.get('reason') or '-'} phase {rec.get('phase')} "
            f"executed {rec.get('executed')}")


def _active(rec) -> bool:
    return isinstance(rec, dict) and rec.get("state") not in TERMINAL


def _ended(rec, mid: str) -> bool:
    return isinstance(rec, dict) and rec.get("motion_id") == mid and rec.get("state") in TERMINAL


def _phase(status: dict, mid: str) -> Optional[str]:
    rec = status.get("motion")
    return rec.get("phase") if isinstance(rec, dict) and rec.get("motion_id") == mid else None


def _record(client: ArmClient, mid: str) -> dict:
    return _ok(client.motion(mid), f"motion {mid}")["motion"]


def _without_age(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k != "age_s"}


def _positions(status: dict) -> List[float]:
    q = status["joints"]["positions"]
    _require(isinstance(q, list), f"status has no joint positions: {status.get('joints')!r}")
    return [float(v) for v in q]


def _ranges(samples) -> str:
    return "[" + ", ".join(f"{r:.4f}" for r in joint_ranges(samples)) + "]"


class _Watch:
    """``status`` asked every ``POLL_S``: the joint samples ``(t, positions)`` and the latest snapshot."""

    def __init__(self, client: ArmClient):
        self.client = client
        self.samples: List[Tuple[float, List[float]]] = []
        self.last: dict = {}

    def poll(self) -> dict:
        st = self.client.status()
        q = (st.get("joints") or {}).get("positions")
        if isinstance(q, list):
            self.samples.append((time.monotonic(), [float(v) for v in q]))
        self.last = st
        return st

    def until(self, pred: Callable[[dict], bool], deadline: float) -> Optional[float]:
        """Poll until ``pred(status)``; the time it held, or None once ``deadline`` (monotonic) has passed."""
        while True:
            if pred(self.poll()):
                return time.monotonic()
            now = time.monotonic()
            if now >= deadline:
                return None
            time.sleep(min(POLL_S, deadline - now))

    def hold(self, end: float) -> None:
        """Keep polling until ``end`` (monotonic)."""
        while time.monotonic() < end:
            time.sleep(max(0.0, min(POLL_S, end - time.monotonic())))
            self.poll()

    def joints(self, since: float = float("-inf")) -> List[List[float]]:
        return [q for t, q in self.samples if t >= since]

    def idle(self, key: str = "motion") -> dict:
        """Wait up to ``MOTION_BUDGET_S`` until status ``key`` (``motion`` or ``gripper_motion``) is not active, so a
        check never starts on what the one before left running; the latest status."""
        t = self.until(lambda s: not _active(s.get(key)), time.monotonic() + MOTION_BUDGET_S)
        _require(t is not None, f"not run: the {key} before is still active: {_brief(self.last.get(key))}")
        return self.last


def _gate(status: dict) -> dict:
    gate = status.get("gate")
    return gate if isinstance(gate, dict) else {}


# ------------------------------------------------------------------ the warm-up

class WarmUpError(Exception):
    """A warm-up step failed; the message says which and why."""


def _warm_step(what: str, fn: Callable[[], None]) -> None:
    try:
        fn()
    except _Fail as exc:
        raise WarmUpError(f"{what}: {exc}") from None
    except ArmApiError as exc:
        raise WarmUpError(f"{what}: {exc}") from None
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise WarmUpError(f"{what}: unexpected reply: {type(exc).__name__}: {exc}") from None


def _wait_for(w: _Watch, pred: Callable[[dict], bool], what: str) -> None:
    _require(w.until(pred, time.monotonic() + MOTION_BUDGET_S) is not None,
             f"{what} not seen within {MOTION_BUDGET_S:.0f} s")


def warm_up_motion(port: int, chain: Chain, timeout: float = WARM_UP_TIMEOUT_S) -> str:
    """Exercise each path of the motion run once, untimed, before its checks: a plan-only motion, a plan-only
    ``move_pose`` to the current tool position (the IK path), a real motion stopped once it is executing, then
    ``estop`` and ``release``. Every request goes to the operator ``port`` with a ``timeout`` s reply timeout and
    every wait is ``MOTION_BUDGET_S``. What was done; ``WarmUpError`` when a step fails."""
    client = ArmClient(port, timeout=timeout)
    w = _Watch(client)
    done: List[str] = []

    def motion(what: str, kind: str, fields: dict, plan_only: bool) -> str:
        mid = motion_id(WARM_UP)
        extra = {"plan_only": True} if plan_only else {}
        _ok(client.request(kind, motion_id=mid, **extra, **fields), f"{kind} {mid}")
        done.append(what)
        return mid

    def plan() -> None:
        kind, fields, _ = far_target(_positions(w.idle()), chain)
        mid = motion(f"{kind} plan only", kind, fields, True)
        _wait_for(w, lambda s: _ended(s.get("motion"), mid), f"the end of {mid}")

    def ik_plan() -> None:
        position = (w.poll().get("tool_pose") or {}).get("position")
        if not isinstance(position, list):
            done.append("no tool position: move_pose skipped")
            return
        mid = motion("move_pose plan only", "move_pose", {"position": position}, True)
        _wait_for(w, lambda s: _ended(s.get("motion"), mid), f"the end of {mid}")

    def stopped_motion() -> None:
        kind, fields, _ = far_target(_positions(w.poll()), chain)
        mid = motion(kind, kind, fields, False)
        _wait_for(w, lambda s: _phase(s, mid) in ("executing", "done") or _ended(s.get("motion"), mid),
                  f"{mid} executing")
        before = _gate(w.last).get("stop")
        _ok(client.stop(), "stop")
        done.append("stop")

        def settled(s: dict) -> bool:
            stop = _gate(s).get("stop")
            answered = (isinstance(stop, dict) and stop != before and stop.get("state") in ("confirmed", "failed"))
            return answered and not _active(s.get("motion"))

        _wait_for(w, settled, f"{mid} ended and the stop answered")

    def estop() -> None:
        _ok(client.estop(reason=ESTOP_REASON), "estop")
        done.append("estop")
        _wait_for(w, lambda s: _gate(s).get("latched") is True, "gate.latched")

    def release() -> None:
        _ok(client.release(), "release")
        done.append("release")
        _wait_for(w, lambda s: _gate(s).get("latched") is False, "gate unlatched")

    for what, fn in (("plan only", plan), ("move_pose plan only", ik_plan), ("stop", stopped_motion),
                     ("estop", estop), ("release", release)):
        _warm_step(what, fn)
    return ", ".join(done)


def warm_up_gripper(port: int, timeout: float = WARM_UP_TIMEOUT_S) -> str:
    """Exercise the gripper path of the fake run once, untimed: ``gripper_close`` on the operator ``port`` with a
    ``timeout`` s reply timeout, then a wait of up to ``MOTION_BUDGET_S`` until it ends. ``WarmUpError`` when it
    fails."""
    client = ArmClient(port, timeout=timeout)

    def close() -> None:
        _Watch(client).idle("gripper_motion")
        mid = motion_id(WARM_UP)
        _ok(client.gripper_close(motion_id=mid), f"gripper_close {mid}")
        _require(client.wait_motion(mid, timeout=MOTION_BUDGET_S, poll_s=POLL_S) is not None,
                 f"{mid} did not end within {MOTION_BUDGET_S:.0f} s")

    _warm_step("gripper_close", close)
    return "gripper_close"


# ------------------------------------------------------------------ the motion run

class _MotionRun:
    """The motion checks, in order; each starts from the arm as the one before left it."""

    def __init__(self, op: ArmClient, app: ArmClient, desc: ArmDescription, chain: Chain):
        self.op, self.app, self.desc, self.chain = op, app, desc, chain
        self.ports = {"operator": op.port, "app": app.port}
        self.instance_id: Optional[str] = None
        self.pose_name: str = next(iter(chain.named_poses))
        self.tool_position: Optional[List[float]] = None

    def capabilities(self) -> Check:
        a, b = self.op.capabilities(), self.app.capabilities()
        self.instance_id = a.get("instance_id")
        got = judge_capabilities(a, self.desc, self.chain.name, self.ports)
        if a == b:
            return got
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        faults = ([got.detail] if got.status == "FAIL" else []) + [
            f"the replies on the operator and the app port differ in {diff}"]
        return Check(got.id, "FAIL", "; ".join(faults))

    def status(self) -> Check:
        _require(self.instance_id is not None, "no instance_id from capabilities to compare with")
        return judge_status(self.app.status(), self.chain, self.instance_id)

    def plan_only(self) -> str:
        w = _Watch(self.op)
        kind, fields, target = far_target(_positions(w.idle()), self.chain)
        mid = motion_id("arm_api.plan_only")
        _ok(self.app.request(kind, plan_only=True, motion_id=mid, **fields), f"{kind} plan_only on the app port")
        t_end = w.until(lambda s: _ended(s.get("motion"), mid), time.monotonic() + MOTION_BUDGET_S)
        _require(t_end is not None, f"{kind} {fields} plan only did not end within {MOTION_BUDGET_S:.0f} s: "
                                    f"{_brief(w.last.get('motion'))}")
        w.hold(t_end + PLAN_WATCH_S)
        rec = _record(self.app, mid)
        _require((rec.get("state"), rec.get("executed")) == ("SUCCEEDED", False),
                 f"{_brief(rec)}, expected SUCCEEDED, executed false")
        plan = rec.get("plan") if isinstance(rec.get("plan"), dict) else {}
        points, final = plan.get("points"), plan.get("final_joints")
        _require(isinstance(points, int) and points >= 2, f"plan.points {points!r}, expected 2 or more")
        _require(isinstance(final, list) and len(final) == len(target), f"plan.final_joints {final!r}")
        d = distance(final, target)
        _require(d <= PLAN_END_TOL_RAD, f"plan.final_joints {final} are {d:.2e} rad from the target {target} "
                                        f"(limit {PLAN_END_TOL_RAD})")
        q = w.joints()
        _require(len(q) >= 2 and still(q), f"the arm moved during a plan-only motion: joint ranges {_ranges(q)} rad "
                                           f"over {len(q)} samples (limit {STILL_EPS})")
        return (f"{kind} {fields.get('name', '(20 % offset)')} plan only: SUCCEEDED, executed false, plan "
                f"{points} points ending {d:.1e} rad from the target; joint ranges {_ranges(q)} rad")

    def move_named(self) -> str:
        w = _Watch(self.op)
        _, fields, pose = far_target(_positions(w.idle()), self.chain, min_rad=0.0)
        self.pose_name = fields["name"]
        mid = motion_id("arm_api.move_named")
        _ok(self.app.move_named(self.pose_name, motion_id=mid), f"move_named {self.pose_name} on the app port")
        rec = self.app.wait_motion(mid, timeout=MOTION_BUDGET_S, poll_s=POLL_S)
        st = w.poll()
        position = (st.get("tool_pose") or {}).get("position")
        if isinstance(position, list):
            self.tool_position = [float(v) for v in position]
        _require(rec is not None, f"move_named {self.pose_name} did not end within {MOTION_BUDGET_S:.0f} s")
        _require((rec.get("state"), rec.get("executed")) == ("SUCCEEDED", True),
                 f"{_brief(rec)}, expected SUCCEEDED, executed true")
        d = distance(_positions(st), pose)
        _require(d <= REACH_TOL, f"after SUCCEEDED the joints are {d:.4f} rad from {self.pose_name} {pose} "
                                 f"(limit {REACH_TOL})")
        _require(self.tool_position is not None, f"status has no tool position: {st.get('tool_pose')!r}")
        return f"move_named {self.pose_name}: SUCCEEDED, executed, joints {d:.4f} rad from the pose"

    def busy_and_stop_mid_move(self) -> List[Check]:
        started: dict = {}

        def busy() -> str:
            w = _Watch(self.op)
            kind, fields, target = far_target(_positions(w.idle()), self.chain)
            mid = motion_id("arm_api.stop_mid_move")
            _ok(self.app.request(kind, motion_id=mid, **fields), f"{kind} on the app port")
            started.update(watch=w, mid=mid, target=target, what=f"{kind} {fields.get('name', '(20 % offset)')}")
            other = next(iter(self.chain.named_poses))
            r = self.op.move_named(other, motion_id=motion_id("arm_api.busy"))
            _require(r.get("result") == "busy", f"move_named {other} on the operator port while {mid} was active: "
                                                f"{r.get('result')} {r.get('reason') or ''}, expected busy")
            return f"move_named {other} on the operator port while {mid} was active: busy ({r.get('reason')})"

        first = _attempt("arm_api.busy", busy)
        if "mid" not in started:
            return [first, Check("arm_api.stop_mid_move", "FAIL", f"not run: the motion did not start: {first.detail}")]
        return [first, _attempt("arm_api.stop_mid_move", lambda: self._stop_mid_move(**started))]

    def _stop_mid_move(self, watch: _Watch, mid: str, target: List[float], what: str) -> str:
        w = watch
        t_exec = w.until(lambda s: _phase(s, mid) in ("executing", "done"), time.monotonic() + MOTION_BUDGET_S)
        rec = w.last.get("motion")
        _require(t_exec is not None, f"{what} was not executing within {MOTION_BUDGET_S:.0f} s: {_brief(rec)}")
        _require(rec.get("phase") == "executing", f"{what} ended before it was seen executing: {_brief(rec)}")
        w.hold(t_exec + EXECUTING_LEAD_S)
        before = _gate(w.last).get("stop")
        states: List[Tuple[float, str]] = []  # the new stop's states as status showed them, with the time since

        def new_stop_state(s: dict) -> Optional[str]:
            stop = _gate(s).get("stop")
            if not isinstance(stop, dict) or (isinstance(before, dict) and stop.get("id") == before.get("id")):
                return None
            if not states or states[-1][1] != stop.get("state"):
                states.append((time.monotonic() - t_stop, stop.get("state")))
            return stop.get("state")

        def cancelled(s: dict) -> bool:
            new_stop_state(s)  # noted while waiting for the record too
            return _ended(s.get("motion"), mid)

        t_stop = time.monotonic()
        _ok(self.app.stop(motion_id=mid), f"stop {mid} on the app port")
        t_cancel = w.until(cancelled, t_stop + CANCEL_WITHIN_S)
        rec = w.last.get("motion")
        _require(t_cancel is not None, f"{mid} had not ended {CANCEL_WITHIN_S} s after the stop: {_brief(rec)}")
        _require((rec.get("state"), rec.get("reason"), rec.get("executed")) == ("CANCELED", "user", True),
                 f"{_brief(rec)}, expected CANCELED user, executed true")
        first = _without_age(rec)
        t_conf = w.until(lambda s: new_stop_state(s) == "confirmed", t_stop + CONFIRM_WITHIN_S)
        seen = ", ".join(f"{state} after {t:.2f} s" for t, state in states) or "none reported"
        _require(t_conf is not None, f"status.gate.stop of this stop: {seen}; expected confirmed within "
                                     f"{CONFIRM_WITHIN_S} s of the stop")
        t_end = max(t_stop + WATCH_S, t_conf + STILL_TAIL_S)
        w.hold(t_end)
        last = _without_age(_record(self.app, mid))
        _require(last == first, f"the record changed after it ended: {first} -> {last}")
        tail = w.joints(since=t_end - STILL_TAIL_S)
        _require(len(tail) >= 2 and still(tail), f"the arm moved after the stop: joint ranges {_ranges(tail)} rad over "
                                                 f"the last {STILL_TAIL_S} s (limit {STILL_EPS})")
        d = distance(tail[-1], target)
        _require(d > REACH_TOL, f"the arm is at the target ({d:.4f} rad from it): it was not stopped mid-move")
        return (f"{what} stopped {t_stop - t_exec:.2f} s into execution: CANCELED user {t_cancel - t_stop:.2f} s and "
                f"stop confirmed {t_conf - t_stop:.2f} s after the stop; unchanged and still, {d:.3f} rad short of the "
                f"target")

    def stop_during_plan(self) -> str:
        _require(self.tool_position is not None,
                 "not run: no tool position was remembered at the named pose (arm_api.move_named)")
        w = _Watch(self.op)
        w.idle()
        mid = motion_id("arm_api.stop_during_plan")
        t0 = time.monotonic()
        moved, stopped = request_pair(self.op.port, ("move_pose", {"position": self.tool_position, "motion_id": mid}),
                                      ("stop", {}))
        _ok(moved, "move_pose on the operator port")
        _ok(stopped, "stop right after it")
        rec = _record(self.op, mid)
        _require((rec.get("state"), rec.get("reason"), rec.get("executed")) == ("CANCELED", "user", False),
                 f"{_brief(rec)}, expected CANCELED user, executed false")
        first = _without_age(rec)
        w.hold(t0 + WATCH_S)
        last = _without_age(_record(self.op, mid))
        _require(last == first, f"the record changed after it ended: {first} -> {last}")
        q = w.joints()
        _require(len(q) >= 2 and still(q), f"the arm moved: joint ranges {_ranges(q)} rad over {WATCH_S} s "
                                           f"(limit {STILL_EPS})")
        pos = ", ".join(f"{v:.3f}" for v in self.tool_position)
        return (f"move_pose [{pos}] and stop back to back: CANCELED user, executed false; unchanged and still for "
                f"{WATCH_S} s")

    def estop_app_port(self) -> str:
        w = _Watch(self.op)
        kind, fields, _ = far_target(_positions(w.idle()), self.chain)
        mid = motion_id("arm_api.estop_app_port")
        what = f"{kind} {fields.get('name', '(20 % offset)')}"
        _ok(self.app.request(kind, motion_id=mid, **fields), f"{kind} on the app port")
        t_exec = w.until(lambda s: _phase(s, mid) in ("executing", "done"), time.monotonic() + MOTION_BUDGET_S)
        rec = w.last.get("motion")
        _require(t_exec is not None, f"{what} was not executing within {MOTION_BUDGET_S:.0f} s: {_brief(rec)}")
        _require(rec.get("phase") == "executing", f"{what} ended before it was seen executing: {_brief(rec)}")
        w.hold(t_exec + EXECUTING_LEAD_S)
        t_estop = time.monotonic()
        _ok(self.app.estop(reason=ESTOP_REASON), "estop on the app port")
        t_latch = w.until(lambda s: _gate(s).get("latched") is True and _ended(s.get("motion"), mid),
                          t_estop + ESTOP_WITHIN_S)
        rec = w.last.get("motion")
        _require(t_latch is not None, f"{ESTOP_WITHIN_S} s after the estop: gate.latched "
                                      f"{_gate(w.last).get('latched')!r}, record {_brief(rec)}")
        _require((rec.get("state"), rec.get("reason")) == ("CANCELED", "estop"),
                 f"{_brief(rec)}, expected CANCELED estop")
        t_conf = w.until(lambda s: _gate(s).get("estop_state") == "confirmed", t_estop + CONFIRM_WITHIN_S)
        _require(t_conf is not None, f"status.gate.estop_state {_gate(w.last).get('estop_state')!r}, not confirmed "
                                     f"within {CONFIRM_WITHIN_S} s of the estop")
        return (f"{what} estopped on the app port {t_estop - t_exec:.2f} s into execution: latched and CANCELED "
                f"estop {t_latch - t_estop:.2f} s, estop confirmed {t_conf - t_estop:.2f} s after it")

    def refused_while_latched(self) -> str:
        w = _Watch(self.op)
        _require(_gate(w.poll()).get("latched") is True, "not run: the gate is not latched")  # else a motion runs
        t0 = time.monotonic()
        faults = []
        for port, client in (("app", self.app), ("operator", self.op)):
            r = client.move_named(self.pose_name, motion_id=motion_id("arm_api.refused_while_latched"))
            if r.get("result") != "estop_active":
                faults.append(f"move_named {self.pose_name} on the {port} port: {r.get('result')} "
                              f"{r.get('reason') or ''}, expected estop_active")
        w.hold(t0 + LATCHED_WATCH_S)
        q = w.joints()
        if not (len(q) >= 2 and still(q)):
            faults.append(f"the arm moved: joint ranges {_ranges(q)} rad over {LATCHED_WATCH_S} s (limit {STILL_EPS})")
        _require(not faults, "; ".join(faults))
        return f"move_named {self.pose_name} on both ports: estop_active; still for {LATCHED_WATCH_S} s"

    def release_ports(self) -> str:
        r = self.app.release()
        _require(r.get("result") == "not_allowed",
                 f"release on the app port: {r.get('result')} {r.get('reason') or ''}, expected not_allowed")
        w = _Watch(self.op)
        _require(_gate(w.poll()).get("latched") is True,
                 f"the gate is not latched after release on the app port: {w.last.get('gate')!r}")
        t0 = time.monotonic()
        _ok(self.op.release(), "release on the operator port")
        t_rel = w.until(lambda s: _gate(s).get("latched") is False, t0 + RELEASE_WITHIN_S)
        _require(t_rel is not None, f"the gate is still latched {RELEASE_WITHIN_S} s after release on the operator "
                                    f"port: {w.last.get('gate')!r}")
        mid = motion_id("arm_api.release_ports")
        _ok(self.app.move_named(self.pose_name, motion_id=mid), f"move_named {self.pose_name} after the release")
        rec = self.app.wait_motion(mid, timeout=MOTION_BUDGET_S, poll_s=POLL_S)
        _require(rec is not None, f"move_named {self.pose_name} did not end within {MOTION_BUDGET_S:.0f} s")
        _require(rec.get("state") == "SUCCEEDED", f"{_brief(rec)}, expected SUCCEEDED")
        return (f"release: not_allowed on the app port, ok on the operator port (unlatched after "
                f"{t_rel - t0:.2f} s); move_named {self.pose_name} SUCCEEDED")


def motion_checks(op: ArmClient, app: ArmClient, desc: ArmDescription, chain: Chain) -> List[Check]:
    """``checks.MOTION_IDS`` on a running ``arm_command`` with both ports on (the arm's sim adapter)."""
    run = _MotionRun(op, app, desc, chain)
    checks = [_attempt("arm_api.capabilities", run.capabilities), _attempt("arm_api.status", run.status),
              _attempt("arm_api.plan_only", run.plan_only), _attempt("arm_api.move_named", run.move_named)]
    checks += run.busy_and_stop_mid_move()
    checks += [_attempt("arm_api.stop_during_plan", run.stop_during_plan),
               _attempt("arm_api.estop_app_port", run.estop_app_port),
               _attempt("arm_api.refused_while_latched", run.refused_while_latched),
               _attempt("arm_api.release_ports", run.release_ports)]
    return checks


# ------------------------------------------------------------------ the fake run

def fake_checks(op: ArmClient, off_port: int, desc: ArmDescription, motion_instance_id: Optional[str] = None,
                end_effector: Optional[str] = None) -> List[Check]:
    """``checks.FAKE_IDS`` on a running ``arm_command`` whose app port is off, every request on the operator port.
    ``off_port``: where the app port would be (nothing may answer there); ``motion_instance_id``: the motion run's
    (the fake run is a new process, so its own differs); ``end_effector``: the fake adapter's (None: the gripper
    checks are SKIP)."""
    chain = commandable_chain(desc)

    def app_port_off() -> str:
        caps = op.capabilities()
        faults = []
        ports = caps.get("ports")
        if not (isinstance(ports, dict) and ports.get("app") is None and ports.get("operator") == op.port):
            faults.append(f"capabilities.ports {ports!r}, expected operator {op.port} and app null")
        try:
            r = ArmClient(off_port, timeout=API_TIMEOUT_S).request("status")
            faults.append(f"status sent to the app port {off_port} got a reply: {r.get('result')}")
        except ArmApiError:
            pass
        judged = judge_capabilities(caps, desc, chain.name, {"operator": op.port, "app": None})
        if judged.status == "FAIL":
            faults.append(judged.detail)
        if motion_instance_id is not None and caps.get("instance_id") == motion_instance_id:
            faults.append(f"instance_id {caps.get('instance_id')} is the motion run's: expected a new one")
        _require(not faults, "; ".join(faults))
        new = "new instance_id" if motion_instance_id is not None else "no motion run instance_id to compare"
        return (f"ports {ports}; status to {off_port} got no reply within {API_TIMEOUT_S} s; capabilities pass; "
                f"{new}")

    def gripper() -> str:
        st = _Watch(op).idle("gripper_motion")
        caps = op.capabilities()
        faults = []
        if caps.get("end_effector") != {"kind": "gripper"}:
            faults.append(f"capabilities.end_effector {caps.get('end_effector')!r}, expected {{'kind': 'gripper'}}")
        if caps.get("resources") != ["arm", "gripper"]:
            faults.append(f"capabilities.resources {caps.get('resources')!r}, expected ['arm', 'gripper']")
        if "gripper_open" not in (caps.get("commands") or {}):
            faults.append("capabilities.commands does not list gripper_open")
        if st.get("gripper") is None:
            faults.append("status.gripper is null")
        _require(not faults, "; ".join(faults))
        mid = motion_id("arm_api.gripper")
        _ok(op.gripper_open(motion_id=mid), "gripper_open")
        rec = op.wait_motion(mid, timeout=MOTION_BUDGET_S, poll_s=POLL_S)
        _require(rec is not None and (rec.get("state"), rec.get("result")) == ("SUCCEEDED", "reached"),
                 f"gripper_open: {_brief(rec)} result {(rec or {}).get('result')}, expected SUCCEEDED reached")
        mid = motion_id("arm_api.gripper")
        _ok(op.gripper_close(motion_id=mid), "gripper_close")
        rec = op.wait_motion(mid, timeout=MOTION_BUDGET_S, poll_s=POLL_S)
        _require(rec is not None and rec.get("state") == "SUCCEEDED" and rec.get("result") in ("reached", "blocked"),
                 f"gripper_close: {_brief(rec)} result {(rec or {}).get('result')}, expected SUCCEEDED reached or "
                 f"blocked")
        return f"declared and reported; gripper_open SUCCEEDED reached, gripper_close SUCCEEDED {rec.get('result')}"

    def gripper_busy() -> str:
        _Watch(op).idle("gripper_motion")
        a, b = motion_id("arm_api.gripper_busy"), motion_id("arm_api.gripper_busy")
        first, second = request_pair(op.port, ("gripper", {"position": 0.5, "motion_id": a}),
                                     ("gripper", {"position": 1.0, "motion_id": b}))
        _ok(first, "gripper 0.5")
        _require(second.get("result") == "busy", f"gripper 1.0 right after gripper 0.5: {second.get('result')} "
                                                 f"{second.get('reason') or ''}, expected busy")
        rec = op.wait_motion(a, timeout=MOTION_BUDGET_S, poll_s=POLL_S)
        _require(rec is not None and rec.get("state") == "SUCCEEDED", f"gripper 0.5: {_brief(rec)}, expected "
                                                                      f"SUCCEEDED")
        return f"gripper 0.5 and 1.0 back to back: the second busy; the first SUCCEEDED {rec.get('result')}"

    checks = [_attempt("arm_api.app_port_off", app_port_off)]
    if end_effector is None:
        why = "the fake adapter declares no gripper (end_effector)"
        return checks + [Check(i, "SKIP", why) for i in GRIPPER_IDS]
    return checks + [_attempt("arm_api.gripper", gripper), _attempt("arm_api.gripper_busy", gripper_busy)]


# ------------------------------------------------------------------ the runs

def _run_flow(report: dict, packages: List[Package], adapter: Adapter, name: str, workspace: Path, out_dir: Path,
              dora: str, denv: Dict[str, str], operator_port: int, app_port: Optional[int], ids: Sequence[str],
              body: Callable[[ArmClient, dict], List[Check]], log: Callable[[str], None],
              warm: Optional[Callable[[int], str]] = None) -> Tuple[List[Check], Optional[dict]]:
    """Render, start, boot, ``warm(operator port)``, ``body(operator client, capabilities)``, stop.
    ``(checks, capabilities at boot)``."""
    try:
        rendered = render_arm_api(packages, adapter.name, workspace, operator_port, app_port, name)
    except (RenderError, PackageError, DescriptionError, OSError) as exc:
        reason = f"the flow did not render: {exc}".replace("\n", " ")
        return [Check(i, "FAIL", reason) for i in ids], None
    yml = write_rendered(rendered, workspace)
    report["flows"][name] = rendered.render_id
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{name}.dora.log"
    app_text = "off" if app_port is None else str(app_port)
    log(f"  arm_api: running {yml} ({adapter.name}; operator port {operator_port}, app port {app_text})")
    t0 = time.monotonic()
    proc = start_dataflow(dora, yml, log_path, denv)
    try:
        op = ArmClient(operator_port, timeout=API_TIMEOUT_S)
        caps, why = boot(op, proc)
        log(f"  arm_api: {why}")
        ready = caps is not None
        if ready and warm is not None:
            t_warm = time.monotonic()
            try:
                done = warm(operator_port)
                log(f"  arm_api: warm-up done in {time.monotonic() - t_warm:.1f} s ({done})")
            except WarmUpError as exc:
                ready, why = False, f"warm-up: {exc}"
                log(f"  arm_api: {why}")
        checks = body(op, caps) if ready else [Check(i, "FAIL", f"not run: {why}") for i in ids]
    finally:
        ended = stop_dataflow(proc)
        text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        report["runs"].append({"flow": name, "adapter": adapter.name, **ended, "tracebacks": text.count(TRACEBACK),
                               "dora_log": str(log_path)})
        log(f"  arm_api: dora run ended ({ended['stopped']}, exit {ended['exit_code']}, "
            f"{time.monotonic() - t0:.0f} s)")
    return checks, caps


def run_arm_api(packages: Sequence[Union[Path, Package]], arm: str, workspace: Path, work: Path,
                operator_port: Optional[int] = None, app_port: Optional[int] = None,
                log: Callable[[str], None] = print) -> dict:
    """Run the motion run and the fake run; returns the report (also written to ``<work>/arm_api/report.json``):
    ``{arm, flows: {name: render_id}, ports, runs: [{flow, adapter, exit_code, stopped, tracebacks, dora_log}],
    checks: [{id, status, detail}]}``. ``UsageError``: the packages do not load, the arm is not in them, the ports
    are equal, or dora is not found when a run needs it."""
    try:
        loaded = with_arm_command(packages)
    except (PackageError, DescriptionError, OSError) as exc:
        raise UsageError(f"the packages did not load: {str(exc).splitlines()[0]}") from None
    if not any(arm in p.provides_arms for p in loaded):
        raise UsageError(f"arm {arm!r} is not provided by the packages {[p.name for p in loaded]}")
    if operator_port is not None and operator_port == app_port:
        raise UsageError(f"the operator and the app port are both {operator_port}; they must differ")
    workspace = Path(workspace).resolve()
    out_dir = Path(work).resolve() / "arm_api"
    op_port = operator_port if operator_port is not None else free_udp_port()
    app_p = app_port if app_port is not None else _free_port_except(op_port)
    report: dict = {"arm": arm, "flows": {}, "ports": {"operator": op_port, "app": app_p}, "runs": [], "checks": []}

    sim, sim_why = find_sim(loaded, arm)
    fake = find_fake(loaded, arm)
    dora, denv = None, None
    if sim is not None or fake is not None:
        denv = dora_env()
        dora = find_dora(denv)
        if dora is None:
            raise UsageError("dora not found (put the dora CLI on PATH or in this interpreter's environment)")

    checks: List[Check] = []
    motion_iid = None
    if sim is None:
        why = f"the motion checks run on the arm's sim adapter, as L2 does: {sim_why}"
        checks += [Check(i, "SKIP", why) for i in MOTION_IDS]
    else:
        pkg, adapter = sim
        desc = pkg.arm(arm)
        app = ArmClient(app_p, timeout=API_TIMEOUT_S)
        chain = commandable_chain(desc)
        got, caps = _run_flow(report, loaded, adapter, f"arm_api_{arm}", workspace, out_dir, dora, denv, op_port,
                              app_p, MOTION_IDS, lambda op, _: motion_checks(op, app, desc, chain), log,
                              warm=lambda port: warm_up_motion(port, chain))
        checks += got
        motion_iid = (caps or {}).get("instance_id")

    if fake is None:
        why = f"arm {arm!r} declares no fake adapter (kind: fake); the app port and gripper checks run on one"
        checks += [Check(i, "SKIP", why) for i in FAKE_IDS]
    else:
        pkg, adapter = fake
        desc = pkg.arm(arm)
        got, _ = _run_flow(report, loaded, adapter, f"arm_api_fake_{arm}", workspace, out_dir, dora, denv, op_port,
                           None, FAKE_IDS,
                           lambda op, _: fake_checks(op, app_p, desc, motion_iid, adapter.end_effector), log,
                           warm=warm_up_gripper if adapter.end_effector is not None else None)
        if adapter.end_effector is None:  # SKIP whatever happened to the run
            why = f"fake adapter {adapter.name} declares no gripper (end_effector)"
            got = [Check(c.id, "SKIP", why) if c.id in GRIPPER_IDS else c for c in got]
        checks += got

    report["checks"] = [c.as_dict() for c in checks]
    write_report(out_dir, report)
    return report
