"""Loopback UDP sockets for the arm_api servers: one datagram is one request, one datagram is the reply."""

import json
import socket

from dora_moveit.arm_api import MAX_DATAGRAM
from dora_moveit.arm_api.server import handle
from dora_moveit.arm_api.wire import make_reply


def make_socket(port: int) -> socket.socket:
    """A non-blocking UDP socket bound to 127.0.0.1:``port`` (0 picks a free port)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("127.0.0.1", port))
        sock.setblocking(False)
    except BaseException:
        sock.close()
        raise
    return sock


def drain(sock: socket.socket, port_kind: str, state, now: float, max_datagrams: int = 64) -> int:
    """Answer the datagrams waiting on ``sock`` (at most ``max_datagrams``); returns how many were read.

    A datagram over MAX_DATAGRAM bytes is answered ``bad_request``; a request the driver could not take
    (``handle`` returns None) gets no reply; errors sending a reply are ignored.
    """
    count = 0
    while count < max_datagrams:
        try:
            data, sender = sock.recvfrom(MAX_DATAGRAM + 1)
        except BlockingIOError:
            break
        except OSError:  # e.g. ConnectionRefusedError from an ICMP error on an earlier reply: keep draining
            count += 1
            continue
        count += 1
        if len(data) > MAX_DATAGRAM:
            reply = make_reply(None, "bad_request", f"datagram over {MAX_DATAGRAM} bytes")
        else:
            reply = handle(data, port_kind, state, now)
        if reply is None:
            continue
        try:
            payload = json.dumps(reply).encode("ascii")  # ensure_ascii: lone surrogates are escaped, never raise
            sock.sendto(payload, sender)
        except OSError:
            pass
        except Exception as exc:  # a reply that cannot be serialized is not delivered
            print(f"[arm_command] reply not serializable, no reply: {type(exc).__name__}: {exc}", flush=True)
    return count
