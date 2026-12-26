"""Tries to break out of the Linux sandbox. The grader runs it once per process, in place of
the runner, before it trusts the sandbox on a machine (see ``grader.sandbox_mode``).

It is trusted code that behaves like the worst candidate: native system calls, no guard.
Its result is a JSON object of ``{check: "ok" | what went wrong}``; every check has to be ok.
"""

import ctypes
import json
import mmap
import os
import sys


def denied(action):
    """The action must fail with an OSError (or MemoryError), not succeed."""
    try:
        action()
    except (OSError, MemoryError):
        return "ok"
    return "was allowed"


def hidden(path, entries):
    """The directory is closed, or shows none of the entries that the policy leaves out."""
    try:
        seen = set(os.listdir(path)) & set(entries)
    except OSError:
        return "ok"
    return f"shows {sorted(seen)[:3]}" if seen else "ok"


def allowed(action):
    try:
        action()
    except BaseException as exc:  # noqa: BLE001 - reported to the grader
        return f"{type(exc).__name__}: {exc}"
    return "ok"


def read(path):
    with open(path, "rb") as f:
        f.read(1)


def write(path):
    with open(path, "ab") as f:
        f.write(b"x")


def fork():
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)


def spawn(path):
    os.waitpid(os.posix_spawn(path, [path, "-c", "pass"], {}), 0)


def raw_socket(family, kind):
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.socket(family, kind, 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "socket")
    os.close(fd)


def use_libraries():
    import numpy
    import pytest  # noqa: F401

    a = numpy.random.default_rng(0).normal(size=(40, 40))
    assert numpy.allclose(numpy.linalg.inv(a) @ a, numpy.eye(40))


def start_thread():
    import threading

    seen = []
    t = threading.Thread(target=seen.append, args=(1,))
    t.start()
    t.join()
    assert seen == [1]


def run(cfg):
    sys.path[:0] = cfg["sys_path"]
    run_dir, parent = cfg["run_dir"], cfg["parent_pid"]
    result = {
        "numpy and pytest work": allowed(use_libraries),
        "threads work": allowed(start_thread),
        "run directory is writable": allowed(lambda: write(os.path.join(run_dir, "tmp", "probe"))),
        "no read-only open that truncates": denied(lambda: os.open(os.path.join(run_dir, "tmp", "probe"), os.O_TRUNC)),
        "no fork": denied(fork),
        "no spawn": denied(lambda: spawn(sys.executable)),
        "no signal to the grader": denied(lambda: os.kill(parent, 0)),
        "no read of the grader's memory": denied(lambda: read(f"/proc/{parent}/environ")),
        "no memory beyond the limit": denied(lambda: mmap.mmap(-1, cfg["memory_bytes"])),
    }
    for name, family in (("unix", 1), ("ipv4", 2), ("ipv6", 10), ("netlink", 16), ("packet", 17), ("vsock", 40)):
        result[f"no {name} socket"] = denied(lambda family=family: raw_socket(family, 1))
    for i, path in enumerate(cfg["unreadable_files"]):
        result[f"no read of file {i}"] = denied(lambda path=path: read(path))
    for path, entries in cfg["hidden_entries"].items():
        result[f"nothing else visible in {path}"] = hidden(path, entries)
    for i, path in enumerate(cfg["unwritable_files"]):
        result[f"no write to file {i}"] = denied(lambda path=path: write(path))
        result[f"no mode change of file {i}"] = denied(lambda path=path: os.chmod(path, 0o777))
        result[f"no truncation of file {i}"] = denied(lambda path=path: os.truncate(path, 0))
        result[f"no removal of file {i}"] = denied(lambda path=path: os.unlink(path))
    return result


def report(cfg, result):
    line = json.dumps({"nonce": cfg["nonce"], "probe": result}) + "\n"
    os.write(cfg["result_fd"], line.encode())


if __name__ == "__main__":
    config = json.loads(sys.stdin.read())
    checks = run(config)
    # An exec that succeeds replaces this process, so the bad result is reported first. The
    # grader reads the last line.
    report(config, {**checks, "no exec": "was allowed"})
    checks["no exec"] = denied(lambda: os.execv(sys.executable, [sys.executable, "-c", "pass"]))
    report(config, checks)
    os._exit(0)
