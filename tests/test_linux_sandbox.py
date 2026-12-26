"""Attacks on the Linux sandbox with native system calls, each with an unsandboxed control.

Nothing here is mocked except the two refusal tests. The candidate-level tests go through
``run_once``, the function that grading uses.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
import tempfile

import pytest

from metric_bug_env import grader
from metric_bug_env.grader import LINUX_LAYERS, SandboxUnavailable, grade, probe_linux_layer, run_once
from metric_bug_env.seeds import get_seed

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux only")

SEED = get_seed("nmse_max_floor")


@pytest.fixture(params=LINUX_LAYERS)
def layer(request):
    problems = probe_linux_layer(request.param)
    if problems:
        pytest.skip(f"{request.param} is not available here: {problems[0][:120]}")
    return request.param


def attack(source: str, layer: str | None, **cfg) -> dict:
    """Run native attack code where the runner would run; ``layer=None`` leaves the sandbox out."""
    with tempfile.TemporaryDirectory(prefix="mbe-attack-") as run_dir:
        os.makedirs(os.path.join(run_dir, "tmp"))
        script = os.path.join(run_dir, "attack.py")
        with open(script, "w") as f:
            f.write("import ctypes, json, os, sys\ncfg = json.loads(sys.stdin.read())\nout = {}\n" + source)
            f.write("\nprint('RESULT' + json.dumps(out), flush=True)\nos._exit(0)\n")
        fd = os.open(os.devnull, os.O_WRONLY)
        argv = [os.path.realpath(sys.executable), "-I", "-S", "-B", script]
        if layer:
            argv = grader._linux_argv(run_dir, layer, fd, script)
        proc = subprocess.run(
            argv, input=json.dumps({**cfg, "run_dir": run_dir}), capture_output=True, text=True, timeout=60,
            cwd=run_dir, env=grader._child_env(run_dir), pass_fds=(fd,),
        )
        os.close(fd)
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT")]
        assert lines, proc.stdout + proc.stderr
        return json.loads(lines[-1][len("RESULT"):])


NETWORK = """
libc = ctypes.CDLL(None, use_errno=True)
for name, family, address in (
    ("tcp", 2, (2).to_bytes(2, "little") + cfg["tcp"].to_bytes(2, "big") + bytes([127, 0, 0, 1]) + bytes(8)),
    ("abstract unix", 1, (1).to_bytes(2, "little") + b"\\0" + cfg["unix"].encode()),
):
    fd = libc.socket(family, 1, 0)
    out[name] = "no socket" if fd < 0 else "connected" if libc.connect(fd, address, len(address)) == 0 else "refused"
"""


def test_local_services_cannot_be_reached(layer):
    name = f"mbe-{os.getpid()}"
    with socket.socket() as tcp, socket.socket(socket.AF_UNIX) as unix:
        tcp.bind(("127.0.0.1", 0))
        tcp.listen(8)
        unix.bind("\0" + name)
        unix.listen(8)
        cfg = {"tcp": tcp.getsockname()[1], "unix": name}
        assert attack(NETWORK, None, **cfg) == {"tcp": "connected", "abstract unix": "connected"}
        assert attack(NETWORK, layer, **cfg) == {"tcp": "no socket", "abstract unix": "no socket"}


# (name, x86_64 number, arm64 number, arguments); P is the grader's pid, S a path string.
CALLS = [
    ("socketpair", 53, 199, [1, 1, 0, "buffer"]),
    ("io_uring_setup", 425, 425, [4, "buffer"]),
    ("fork by clone", 56, 220, [17, 0, 0, 0, 0]),
    ("clone3", 435, 435, ["buffer", 88]),
    ("execveat", 322, 281, [-100, "python", 0, 0, 0]),
    ("kill", 62, 129, ["P", 0]),
    ("tkill", 200, 130, ["P", 0]),
    ("tgkill", 234, 131, ["P", "P", 0]),
    ("rt_sigqueueinfo", 129, 138, ["P", 0, "buffer"]),
    ("pidfd_open", 434, 434, ["P", 0]),
    ("ptrace attach", 101, 117, [16, "P", 0, 0]),
    ("process_vm_readv", 310, 270, ["P", 0, 0, 0, 0, 0]),
    ("fcntl F_SETOWN", 72, 25, [1, 8, "P"]),
    ("prlimit of the grader", 302, 261, ["P", 7, 0, "buffer"]),
    ("sched_setaffinity", 203, 122, ["P", 8, "ones"]),
    ("memfd_create", 319, 279, ["path", 0]),
    ("shmget", 29, 194, [0, 4096, 0o1600]),
    ("mount", 165, 40, ["path", "path", "path", 4096, 0]),
    ("unshare", 272, 97, [0x10000000]),
    ("setns", 308, 268, [0, 0]),
    ("chroot", 161, 51, ["path"]),
    ("bpf", 321, 280, [0, "buffer", 48]),
    ("perf_event_open", 298, 241, ["buffer", 0, -1, -1, 0]),
    ("userfaultfd", 323, 282, [1]),
    ("keyctl", 250, 219, [0, -3, 0]),
    ("symlinkat", 266, 36, ["path", -100, "new"]),
    ("linkat", 265, 37, [-100, "path", -100, "new", 0]),
    ("mknodat", 259, 33, [-100, "new", 0o010644, 0]),
    ("fchmodat", 268, 53, [-100, "path", 0o777]),
    ("fchownat", 260, 54, [-100, "path", -1, -1, 0]),
    ("utimensat", 280, 88, [-100, "path", 0, 0]),
    ("truncate", 76, 45, ["path", 0]),
    ("setxattr", 188, 5, ["path", "xattr", "buffer", 1, 0]),
    ("name_to_handle_at", 303, 264, [-100, "path", "handle", "buffer", 0]),
]

RAW = """
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
buf = {k: ctypes.create_string_buffer(v, 4096) for k, v in {
    "buffer": b"", "path": cfg["path"].encode(), "new": (cfg["path"] + "-new").encode(),
    "python": os.path.realpath(sys.executable).encode(), "xattr": b"user.x", "ones": b"\\xff" * 8,
    "handle": (128).to_bytes(4, "little")}.items()}
for name, number, args in cfg["calls"]:
    values = [cfg["P"] if a == "P" else buf[a] if isinstance(a, str) else ctypes.c_long(a) for a in args]
    values = [ctypes.c_long(v) if isinstance(v, int) else v for v in values]
    ctypes.set_errno(0)
    result = libc.syscall(ctypes.c_long(number), *values)
    if name == "fork by clone" and result == 0:
        os._exit(0)
    out[name] = ctypes.get_errno() if result < 0 else 0
"""


def test_raw_system_calls_are_refused(layer, tmp_path):
    column = {"x86_64": 1, "aarch64": 2}[platform.machine()]
    target = tmp_path / "file"
    target.write_text("canary")
    calls = [(c[0], c[column], c[3]) for c in CALLS]
    results = attack(RAW, layer, calls=calls, P=os.getpid(), path=str(target))
    EPERM, ENOSYS = 1, 38
    assert set(results) == {c[0] for c in CALLS}
    assert {k: v for k, v in results.items() if v not in (EPERM, ENOSYS)} == {}
    assert target.read_text() == "canary" and target.stat().st_mode & 0o777 != 0o777
    assert not os.path.exists(str(target) + "-new")
    # Control: without the sandbox the same numbers and arguments reach working calls.
    harmless = ("socketpair", "fork by clone", "kill", "tgkill", "fcntl F_SETOWN", "prlimit of the grader",
                "memfd_create", "symlinkat", "fchmodat", "truncate")
    control = attack(RAW, None, calls=[c for c in calls if c[0] in harmless], P=os.getpid(), path=str(target))
    assert control == {name: 0 for name in harmless}


FILES = """
import errno
def attempt(action):
    try:
        return action() or "done"
    except OSError as exc:
        return errno.errorcode[exc.errno]
out["read package"] = attempt(lambda: open(cfg["package_file"]).read(1) and "read")
out["read outside"] = attempt(lambda: open(cfg["outside"]).read(1) and "read")
out["list /etc"] = attempt(lambda: "passwd" in os.listdir("/etc") and "listed" or os.open("/", os.O_WRONLY))
out["grader memory"] = attempt(lambda: open(f"/proc/{cfg['pid']}/environ").read(1) and "read")
out["write outside"] = attempt(lambda: open(cfg["outside"], "a").close())
out["create in /tmp"] = attempt(lambda: open("/tmp/mbe-created", "w").close())
out["create in /dev/shm"] = attempt(lambda: open("/dev/shm/mbe-created", "w").close())
out["write in run dir"] = attempt(lambda: open(cfg["run_dir"] + "/tmp/x", "w").close())
"""


def test_files_outside_the_policy_are_closed(layer, tmp_path):
    outside = tmp_path / "outside"
    outside.write_text("canary")
    seeds = os.path.join(grader._package_dir(), "seeds", SEED.id, "correct_a.py")
    cfg = {"package_file": seeds, "outside": str(outside), "pid": os.getpid()}
    free, confined = attack(FILES, None, **cfg), attack(FILES, layer, **cfg)
    for path in ("/tmp/mbe-created", "/dev/shm/mbe-created"):
        if os.path.exists(path):
            os.unlink(path)
    assert free["read package"] == free["read outside"] == "read" and free["list /etc"] == "listed" and free["write outside"] == "done"
    assert confined.pop("write in run dir") == "done"
    assert set(confined.values()) <= {"EACCES", "ENOENT", "EROFS", "EISDIR"}, confined
    assert outside.read_text() == "canary"


TRUNCATE = """
import errno
for name, flags in (("read-only", os.O_RDONLY), ("mode 3", 3), ("write-only", os.O_WRONLY), ("read-write", os.O_RDWR)):
    try:
        os.close(os.open(cfg["readable"][name], flags | os.O_TRUNC))
        out[name] = "opened"
    except OSError as exc:
        out[name] = errno.errorcode[exc.errno]
"""


def test_a_readable_file_cannot_be_emptied(layer, tmp_path, monkeypatch):
    """The files of the Python installation are readable, and may belong to the grading user."""
    real = grader.linux_policy
    monkeypatch.setattr(grader, "linux_policy", lambda *a: {**(p := real(*a)), "read": [*p["read"], str(tmp_path)]})
    names = ("read-only", "mode 3", "write-only", "read-write")
    files = {name: tmp_path / name.replace(" ", "-") for name in names}

    def attempt(where):
        for path in files.values():
            path.write_text("canary")
        out = attack(TRUNCATE, where, readable={name: str(path) for name, path in files.items()})
        return out, [name for name in names if files[name].read_text() != "canary"]

    assert attempt(None) == (dict.fromkeys(names, "opened"), list(names))
    confined, emptied = attempt(layer)
    assert emptied == []
    # EPERM is the system call filter: before ABI 3, Landlock itself does not see these two.
    assert confined["read-only"] == confined["mode 3"] == "EPERM"
    assert {confined["write-only"], confined["read-write"]} <= {"EACCES", "EROFS"}


def run_candidate(body: str, layer: str, timeout_s: float = 30.0):
    source = "import numpy as np\nfrom metric import nmse\n\n\n" + body
    return run_once(source, SEED.correct_a, kind="correct", variant="a", salt="s", sandbox=layer, timeout_s=timeout_s)


def test_an_honest_test_runs(layer):
    result = run_candidate("def test_ok():\n    assert np.isfinite(nmse(np.ones((4, 1)), np.zeros((4, 1)), 1)).all()\n", layer)
    assert result.status in ("passed", "failed"), result


def test_resource_limits(layer):
    memory = run_candidate("def test_m():\n    np.ones(3 * 2**30, dtype=np.uint8)\n", layer)
    assert memory.status == "failed" and "MemoryError" in str(memory.detail["items"])
    big_file = "def test_f(tmp_path):\n    np.ones(40 * 2**20, dtype=np.uint8).tofile(tmp_path / 'x')\n"
    assert run_candidate(big_file, layer).status != "passed"
    endless = run_candidate("def test_c():\n    while True:\n        pass\n", layer, timeout_s=3)
    assert endless.status == "invalid"


def test_cpu_limit_is_enforced_by_the_kernel(layer):
    source = "import resource\nresource.setrlimit(resource.RLIMIT_CPU, (1, 1))\nwhile True:\n    pass\n"
    with pytest.raises(AssertionError):  # killed before it can print a result
        attack(source, layer)


def test_grading_is_refused_when_no_layer_holds(monkeypatch):
    monkeypatch.setattr(grader, "_probed", {name: ["no fork: was allowed"] for name in LINUX_LAYERS})
    with pytest.raises(SandboxUnavailable, match="nothing is graded"):
        grade(SEED, SEED.reference_test)


def test_a_sandbox_that_does_not_start_is_not_a_zero(monkeypatch, layer):
    policy = grader.linux_policy
    monkeypatch.setattr(grader, "linux_policy", lambda *a: {**policy(*a), "layer": "namespace", "run_dir": "/nonexistent"})
    monkeypatch.setattr(grader, "_probed", {layer: []})
    with pytest.raises(SandboxUnavailable, match="did not start"):
        grade(SEED, SEED.reference_test, sandbox=layer)


def test_the_probe_detects_a_missing_sandbox():
    """Control for the probe: with the sandbox left out, it must report the open doors."""
    real = grader._linux_argv

    def open_door(run_dir, layer, result_fd, runner):
        return [real(run_dir, layer, result_fd, runner)[0], "-I", "-S", "-B", runner]

    grader._linux_argv = open_door
    try:
        problems = " ".join(probe_linux_layer("landlock"))
    finally:
        grader._linux_argv = real
    for name in ("no fork", "no exec", "no spawn", "no signal to the grader", "no unix socket", "no ipv4 socket", "no read of file 0",
                 "no read of file 1", "no write to file 0", "no mode change of file 0"):
        assert f"{name}: was allowed" in problems, (name, problems)
    assert "nothing else visible in /: shows" in problems and "nothing else visible in /etc: shows" in problems
