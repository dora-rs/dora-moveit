"""arm_client -- reference client of the arm command interface arm_api 1.0 (docs/ARM_API.md), standard library only.

Talks to the ``arm_command`` app (loopback UDP): its app port (default 9989) or, with ``--operator``, its operator
port (default 9988, the one that also accepts ``release``). Nothing from dora_moveit is imported: copy this file
anywhere and run it, or import it from any process or any dora version.

    from arm_client import ArmClient
    arm = ArmClient()                                   # 127.0.0.1:9989 (or $ARM_API_APP_PORT)
    r = arm.move_named("home")                          # r["result"]: ok / estop_active / gate_unknown / busy / refused
    final = arm.wait_motion(r["motion_id"], timeout=30)  # the motion record once it ended (None on timeout)
    arm.stop(); arm.estop(); arm.status()

CLI: arm_client.py [--port P] [--operator] [--host H] [--timeout S] capabilities | status | motion ID |
     move_named NAME | move_joints Q [Q ...] | move_pose X Y Z [--orientation QX QY QZ QW] | move_relative DX DY DZ |
     gripper POSITION | gripper_open | gripper_close | stop [MOTION_ID] | estop [--reason R] | release
     (motion and gripper commands take [--motion-id ID] [--wait S]; arm motions also [--plan-only])
     Prints the reply as one JSON line; with --wait the acknowledgement first, then the reply again with "final"
     once the wait is over. Exit 0 ok, 1 rejected, 2 no reply."""
import argparse
import itertools
import json
import os
import secrets
import socket
import sys
import time

DEFAULT_APP_PORT = 9989
DEFAULT_OPERATOR_PORT = 9988
TERMINAL = ("SUCCEEDED", "ABORTED", "CANCELED")
ESTOP_REASON_MAX = 64  # the server cuts a longer reason; cutting it here keeps the datagram small
# Request ids (and so default motion ids) are "<prefix>-<n>": the prefix is 6 random hex digits made once per
# process and the counter is shared by every client of the process, so ids do not repeat within a process, and a
# restarted client (a new process, perhaps with the same pid) practically never reuses the ids of the run before.
_PREFIX = f"c{secrets.token_hex(3)}"
_IDS = itertools.count(1)


class ArmApiError(Exception):
    """No reply within the timeout, or a reply that is not a JSON object."""


def _env_port(name, default):
    value = os.environ.get(name, "")
    try:
        return int(value)
    except ValueError:
        return default


class ArmClient:
    """One UDP request per call (one socket each); every method returns the server's reply dict."""

    def __init__(self, port=None, host="127.0.0.1", timeout=1.0):
        self.port = port if port is not None else _env_port("ARM_API_APP_PORT", DEFAULT_APP_PORT)
        self.host = host
        self.timeout = timeout

    def request(self, cmd, **fields):
        """Send ``{"cmd": cmd, "id": ..., **fields}`` and return the reply with the same id (or a null id).
        Replies with another id are skipped until the timeout; ArmApiError when none arrives or it is not JSON."""
        rid = f"{_PREFIX}-{next(_IDS)}"
        payload = json.dumps({"cmd": cmd, "id": rid, **fields}).encode("utf-8")
        deadline = time.monotonic() + self.timeout
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.sendto(payload, (self.host, self.port))
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ArmApiError(f"no reply to {cmd} from {self.host}:{self.port} within {self.timeout} s")
                sock.settimeout(remaining)
                try:
                    data = sock.recv(65536)
                except socket.timeout:
                    continue
                except OSError as exc:  # e.g. connection refused: nothing listens there
                    raise ArmApiError(f"no reply to {cmd} from {self.host}:{self.port}: {exc}") from exc
                try:
                    reply = json.loads(data.decode("utf-8"))
                except ValueError as exc:
                    raise ArmApiError(f"reply to {cmd} is not JSON: {exc}") from exc
                if not isinstance(reply, dict):
                    raise ArmApiError(f"reply to {cmd} is not a JSON object")
                if reply.get("id") is None or reply.get("id") == rid:
                    return reply
        finally:
            sock.close()

    def _payload(self, cmd, key):
        reply = self.request(cmd)
        if not reply.get("ok"):
            raise ArmApiError(f"{cmd}: {reply.get('result')}: {reply.get('reason')}")
        return reply[key]

    def capabilities(self):
        return self._payload("capabilities", "capabilities")

    def status(self):
        return self._payload("status", "status")

    def motion(self, motion_id):
        return self.request("motion", motion_id=motion_id)

    def _motion(self, cmd, plan_only=False, motion_id=None, **fields):
        if plan_only:
            fields["plan_only"] = True
        if motion_id is not None:
            fields["motion_id"] = motion_id
        return self.request(cmd, **fields)

    def move_named(self, name, plan_only=False, motion_id=None):
        return self._motion("move_named", plan_only, motion_id, name=name)

    def move_joints(self, positions=None, joints=None, plan_only=False, motion_id=None):
        fields = {}
        if positions is not None:
            fields["positions"] = list(positions)
        if joints is not None:
            fields["joints"] = dict(joints)
        return self._motion("move_joints", plan_only, motion_id, **fields)

    def move_pose(self, position, orientation=None, plan_only=False, motion_id=None):
        fields = {"position": list(position)}
        if orientation is not None:
            fields["orientation"] = list(orientation)
        return self._motion("move_pose", plan_only, motion_id, **fields)

    def move_relative(self, dx=0.0, dy=0.0, dz=0.0, plan_only=False, motion_id=None):
        return self._motion("move_relative", plan_only, motion_id, dx=dx, dy=dy, dz=dz)

    def gripper(self, position, effort=None, motion_id=None):
        return self._gripper("gripper", effort, motion_id, position=position)

    def gripper_open(self, effort=None, motion_id=None):
        return self._gripper("gripper_open", effort, motion_id)

    def gripper_close(self, effort=None, motion_id=None):
        return self._gripper("gripper_close", effort, motion_id)

    def _gripper(self, cmd, effort, motion_id, **fields):
        if effort is not None:
            fields["effort"] = effort
        return self._motion(cmd, False, motion_id, **fields)

    def stop(self, motion_id=None):
        return self.request("stop", **({} if motion_id is None else {"motion_id": motion_id}))

    def estop(self, reason=None):
        """Always accepted by the server; ``reason`` is cut to 64 characters."""
        if isinstance(reason, str):
            reason = reason[:ESTOP_REASON_MAX]
        return self.request("estop", **({} if reason is None else {"reason": reason}))

    def release(self):
        return self.request("release")

    def wait_motion(self, motion_id, timeout=60.0, poll_s=0.2):
        """Poll ``motion`` until the record is in TERMINAL; return it, or None after ``timeout`` seconds. A poll
        without a usable reply is skipped: polling goes on until the deadline."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                record = self.motion(motion_id).get("motion")
            except ArmApiError:
                record = None
            if isinstance(record, dict) and record.get("state") in TERMINAL:
                return record
            if time.monotonic() >= deadline:
                return None
            time.sleep(min(poll_s, max(0.0, deadline - time.monotonic())))


def _parser():
    p = argparse.ArgumentParser(prog="dora-moveit-arm", description="Command an arm_command app (arm_api 1.0).")
    p.add_argument("--port", type=int, help="UDP port (default $ARM_API_APP_PORT else 9989)")
    p.add_argument("--operator", action="store_true",
                   help="use the operator port ($ARM_API_OPERATOR_PORT else 9988) unless --port is given")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--timeout", type=float, default=1.0, help="seconds to wait for a reply (default 1.0)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def motion_args(sp, plan_only):
        sp.add_argument("--motion-id")
        sp.add_argument("--wait", type=float, metavar="S", help="wait up to S seconds for the motion to end")
        if plan_only:
            sp.add_argument("--plan-only", action="store_true")

    sub.add_parser("capabilities")
    sub.add_parser("status")
    sp = sub.add_parser("motion")
    sp.add_argument("motion_id")
    sp = sub.add_parser("move_named")
    sp.add_argument("name")
    motion_args(sp, True)
    sp = sub.add_parser("move_joints")
    sp.add_argument("positions", type=float, nargs="+", metavar="Q")
    motion_args(sp, True)
    sp = sub.add_parser("move_pose")
    sp.add_argument("position", type=float, nargs=3, metavar=("X", "Y", "Z"))
    sp.add_argument("--orientation", type=float, nargs=4, metavar=("QX", "QY", "QZ", "QW"))
    motion_args(sp, True)
    sp = sub.add_parser("move_relative")
    sp.add_argument("delta", type=float, nargs=3, metavar=("DX", "DY", "DZ"))
    motion_args(sp, True)
    sp = sub.add_parser("gripper")
    sp.add_argument("position", type=float)
    sp.add_argument("--effort", type=float)
    motion_args(sp, False)
    for name in ("gripper_open", "gripper_close"):
        sp = sub.add_parser(name)
        sp.add_argument("--effort", type=float)
        motion_args(sp, False)
    sp = sub.add_parser("stop")
    sp.add_argument("motion_id", nargs="?")
    sp = sub.add_parser("estop")
    sp.add_argument("--reason")
    sub.add_parser("release")
    return p


def _send(client, args):
    cmd = args.cmd
    if cmd in ("capabilities", "status", "release"):
        return client.request(cmd)
    if cmd == "motion":
        return client.motion(args.motion_id)
    if cmd == "stop":
        return client.stop(args.motion_id)
    if cmd == "estop":
        return client.estop(args.reason)
    mid = args.motion_id
    if cmd == "move_named":
        return client.move_named(args.name, args.plan_only, mid)
    if cmd == "move_joints":
        return client.move_joints(args.positions, plan_only=args.plan_only, motion_id=mid)
    if cmd == "move_pose":
        return client.move_pose(args.position, args.orientation, args.plan_only, mid)
    if cmd == "move_relative":
        return client.move_relative(*args.delta, plan_only=args.plan_only, motion_id=mid)
    if cmd == "gripper":
        return client.gripper(args.position, args.effort, mid)
    if cmd == "gripper_open":
        return client.gripper_open(args.effort, mid)
    return client.gripper_close(args.effort, mid)


def main(argv=None):
    args = _parser().parse_args(argv)
    port = args.port
    if port is None and args.operator:
        port = _env_port("ARM_API_OPERATOR_PORT", DEFAULT_OPERATOR_PORT)
    client = ArmClient(port, args.host, args.timeout)
    try:
        reply = _send(client, args)
    except ArmApiError as exc:
        print(f"arm_client: {exc}", file=sys.stderr)
        return 2
    wait = getattr(args, "wait", None)
    final = None
    if reply.get("ok") and wait is not None and isinstance(reply.get("motion_id"), str):
        print(json.dumps(reply), flush=True)  # the acknowledgement (motion_id) first, whatever the wait brings
        final = client.wait_motion(reply["motion_id"], timeout=wait)
        reply = dict(reply, final=final)
    print(json.dumps(reply))
    if not reply.get("ok"):
        return 1
    if "final" in reply:
        if final is None:
            print(f"arm_client: motion {reply['motion_id']} did not end within {args.wait} s", file=sys.stderr)
            return 2
        return 0 if final.get("state") == "SUCCEEDED" else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
