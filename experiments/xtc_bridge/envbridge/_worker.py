"""Sidecar entry point. Runs INSIDE the target env, activated by the parent's shell prelude.

Started as `python -m envbridge._worker <socket_path>` with PYTHONPATH pointing at envbridge's own
parent dir, so it imports even in an env where envbridge is not installed. Connects back to the
parent's listening AF_UNIX socket, then serves one request per loop until the parent closes:

    request  = {"func": "package.module:qualname", "args": [...], "kwargs": {...}}
    response = {"ok": True,  "value": <result>}
             | {"ok": False, "error": "<type>: <message>", "traceback": "<tb>"}

The function is imported fresh and called; only its arguments and return value cross the wire, through
the pickle-free codec. Nothing about the parent env is visible here -- this process is entirely the
target env.
"""
from __future__ import annotations

import importlib
import os
import select
import signal
import socket
import sys
import threading
import time
import traceback

from . import _codec


def _resolve(spec: str):
    """'package.module:qualname' -> the callable."""
    if ":" not in spec:
        raise ValueError(f"envbridge: func spec must be 'module:qualname', got {spec!r}")
    mod_name, qual = spec.split(":", 1)
    obj = importlib.import_module(mod_name)
    for part in qual.split("."):
        obj = getattr(obj, part)
    # an @remote wrapper, possibly under other decorators: run the body, not call() again. __wrapped__
    # is not enough: a functools.wraps decorator on top points it at the @remote wrapper.
    body = getattr(obj, "_envbridge_body", None)
    if body is not None:
        obj = body
    return obj


def _die_with_caller(sock, in_call):
    """Kill this worker if the caller goes away while a call runs. Runs in a daemon thread.

    The main loop sees the socket close only between calls, and one call can read a whole run. A caller that
    was killed (an MPI abort, a SIGKILL) closes nothing itself, but the kernel closes its end of the socket.
    Between calls this does nothing: the main loop then ends on its own. A native call that never releases the
    GIL delays this thread until it returns."""
    poller = select.poll()
    poller.register(sock, select.POLLIN)      # readable means a request, or the end of the stream
    while True:
        poller.poll()
        try:
            if not sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT):
                break                         # the caller's end is closed
        except BlockingIOError:
            pass                              # the main loop took the request first
        except OSError:
            break
        time.sleep(0.5)                       # a request the main loop is reading: look again later
    while not in_call.wait(1.0):              # a request sent just before the hang-up can still start a call
        pass
    if os.getpgrp() == os.getpid():           # started by Worker: take the call's own children along
        os.killpg(os.getpid(), signal.SIGKILL)
    os._exit(1)


def main(argv=None):
    argv = argv or sys.argv[1:]
    sock_path = argv[0]
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(sock_path)
    sock.sendall(b"HI")                       # handshake so the parent knows activation succeeded
    in_call = threading.Event()
    threading.Thread(target=_die_with_caller, args=(sock, in_call), daemon=True).start()
    while True:
        try:
            req = _codec.recv(sock)
        except (ConnectionError, EOFError):
            break                             # parent went away -> exit cleanly
        in_call.set()
        try:
            fn = _resolve(req["func"])
            value = fn(*req.get("args", []), **req.get("kwargs", {}))
            in_call.clear()                   # before the reply: the caller may close as soon as it has it
            _codec.send(sock, {"ok": True, "value": value})
        except BaseException as e:            # report the failure across the wire, keep serving
            in_call.clear()
            _codec.send(sock, {"ok": False,
                               "error": f"{type(e).__name__}: {e}",
                               "traceback": traceback.format_exc()})
    sock.close()


if __name__ == "__main__":
    main()
