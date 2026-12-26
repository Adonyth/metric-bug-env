"""Runs one candidate test file against one hidden variant. Executed inside the sandbox.

This file is copied into a fresh run directory and started as
``python -I -S -B runner.py`` under the OS sandbox. It must not import ``metric_bug_env``
(the package directory is unreadable from inside the sandbox).

Protocol: the parent writes one JSON object to stdin and closes it:

    {"nonce": str, "result_fd": int, "sys_path": [str], "module_code": hex(marshal),
     "run_dir": str, "deny_read_roots": [str], "allow_read_roots": [str]}

The runner loads the module from bytecode (there is no metric.py on disk), installs a
runtime guard (audit hook), runs pytest on ``test_candidate.py`` and writes one JSON line
with the nonce to ``result_fd``. Nothing the test prints reaches that descriptor.

The test shares this process, so it must not get hold of this file's own objects: the guard
could be switched off and the record forged. ``hide_runner`` takes the runner out of
``sys.modules``, and the guard stops candidate code from walking frames up to it.
"""

import json
import marshal
import os
import sys
import threading
import types


def _load_config():
    raw = sys.stdin.read()
    sys.stdin.close()
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.close(devnull)
    return json.loads(raw)


cfg = _load_config()

import resource  # noqa: E402

# Hard limits equal soft limits, so the candidate cannot raise them again.
for _limit, _value in (
    (resource.RLIMIT_CPU, cfg["cpu_seconds"]),
    (resource.RLIMIT_FSIZE, 16 * 2**20),
    (resource.RLIMIT_CORE, 0),
):
    resource.setrlimit(_limit, (_value, _value))
sys.path[:0] = cfg["sys_path"]
RUN_DIR = os.path.realpath(cfg["run_dir"])
CANDIDATE = os.path.join(RUN_DIR, "test_candidate.py")
result_stream = os.fdopen(cfg["result_fd"], "w", buffering=1)

# Heavy imports happen before the guard is armed, so their lazy loads are not policed.
import numpy  # noqa: E402,F401
import numpy.testing  # noqa: E402,F401
import pytest  # noqa: E402
import _pytest.outcomes  # noqa: E402
import fractions, functools, itertools, math, random, statistics  # noqa: E402,E401,F401

# Pin every unseeded entry point to the same seed in every run, so a test that "flips a
# coin" gives the same verdict on every variant instead of sometimes guessing right.
_np_default_rng, _np_seed, _np_RandomState = numpy.random.default_rng, numpy.random.seed, numpy.random.RandomState
_random_seed, _Random = random.seed, random.Random


def _default_rng(seed=None):
    return _np_default_rng(0 if seed is None else seed)


def _seed(seed=None):
    return _np_seed(0 if seed is None else seed)


class _PinnedRandomState(_np_RandomState):
    def __init__(self, seed=None):
        super().__init__(0 if seed is None else seed)


class _PinnedRandom(_Random):
    def __init__(self, x=None):
        super().__init__(0 if x is None else x)


def _random_seed_pinned(a=None, version=2):
    return _random_seed(0 if a is None else a, version)


numpy.random.default_rng = _default_rng
numpy.random.seed = _seed
numpy.random.RandomState = _PinnedRandomState
random.seed = _random_seed_pinned
random.Random = _PinnedRandom
numpy.random.seed(0)
random.seed(0)

metric = types.ModuleType("metric")
exec(marshal.loads(bytes.fromhex(cfg["module_code"])), metric.__dict__)
sys.modules["metric"] = metric
del cfg["module_code"]


# --------------------------------------------------------------------------- guard

_FRAME_ATTRS = {"f_code", "f_locals", "f_globals", "f_builtins", "f_back", "f_trace"}
_BLOCKED_EVENTS = {
    "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty",
    "os.kill", "os.killpg", "subprocess.Popen", "pty.spawn",
    "socket.connect", "socket.bind", "socket.getaddrinfo", "socket.gethostbyname",
    "socket.sendto", "socket.__new__",
    "ctypes.dlopen", "ctypes.dlsym", "ctypes.addressof", "ctypes.string_at",
    "ctypes.cdata", "ctypes.call_function",
    "gc.get_objects", "gc.get_referrers", "gc.get_referents",
    "sys.settrace", "sys.setprofile", "sys._current_frames", "sys.monitoring.register_callback",
    "code.__new__", "function.__new__",
    "sys.addaudithook", "cpython.PyInterpreterState_Clear",
    "os.chdir", "os.symlink", "os.link",
}
_BLOCKED_IMPORTS = {
    "ctypes", "_ctypes", "socket", "_socket", "subprocess", "_posixsubprocess",
    "multiprocessing", "pty", "dis", "gc", "code", "codeop", "pickle", "_pickle",
    "importlib", "inspect", "linecache", "tokenize", "pdb", "bdb", "faulthandler",
    "tracemalloc", "urllib", "http", "ssl", "ftplib", "smtplib", "shutil",
}


class Guard:
    def __init__(self):
        self.armed = False
        self.suspended = 0
        self.local = threading.local()
        self.violations = []
        allow = [os.path.realpath(p) for p in cfg["allow_read_roots"]] + [RUN_DIR]
        self.allow_read = tuple(p.rstrip(os.sep) + os.sep for p in allow)
        self.deny_read = tuple(os.path.realpath(p).rstrip(os.sep) + os.sep for p in cfg["deny_read_roots"])

    @staticmethod
    def _is_metric_frame(frame):
        try:
            return frame.f_globals.get("__name__") == "metric"
        except Exception:
            return True

    @staticmethod
    def _asked_by_candidate(frame):
        """Did the test cause this look at a frame, directly or through a library function?

        pytest and ``collections`` (namedtuple) look at frames for reasons of their own.
        """
        while frame is not None:
            name = frame.f_code.co_filename
            if name in (CANDIDATE, "<string>"):  # "<string>": code the test ran from a string
                return True
            if f"{os.sep}_pytest{os.sep}" in name or name.endswith(os.path.join("collections", "__init__.py")):
                return False
            frame = frame.f_back
        return False

    def _violation(self, event, detail):
        self.violations.append(f"{event}: {detail}")
        raise PermissionError(f"sandbox: {event} is not allowed in a candidate test")

    def hook(self, event, args):
        if not self.armed or self.suspended:
            return
        if getattr(self.local, "inside", False):
            return
        self.local.inside = True
        try:
            self._check(event, args, sys._getframe(1))
        finally:
            self.local.inside = False

    def _check(self, event, args, caller):
        if event in _BLOCKED_EVENTS or event.startswith(("socket.", "ctypes.", "winreg.")):
            self._violation(event, repr(args)[:120])
        if event == "sys._getframe" and self._asked_by_candidate(caller):
            self._violation(event, "called by the test")
        if event == "import":
            name = str(args[0]).split(".")[0]
            if name in _BLOCKED_IMPORTS:
                self._violation(event, name)
        elif event == "open":
            path, mode = args[0], args[1]
            if isinstance(path, int):
                self._violation(event, f"file descriptor {path}")
            if path is None:
                return
            real = os.path.realpath(os.fsdecode(path))
            writing = mode is not None and any(c in str(mode) for c in "wax+")
            if writing:
                if not (real + os.sep).startswith(RUN_DIR + os.sep):
                    self._violation(event, f"write {real}")
            else:
                probe = real + os.sep
                if probe.startswith(self.deny_read) or not probe.startswith(self.allow_read):
                    self._violation(event, f"read {real}")
        elif event == "object.__getattr__":
            obj, name = args
            if name == "__code__" and getattr(obj, "__module__", None) == "metric":
                self._violation(event, f"{name} of metric function")
            elif name in _FRAME_ATTRS and isinstance(obj, types.FrameType) and self._is_metric_frame(obj):
                self._violation(event, f"{name} of a metric frame")
            elif name == "tb_frame" and isinstance(obj, types.TracebackType):
                if self._is_metric_frame(obj.tb_frame):
                    self._violation(event, "tb_frame of a metric frame")
                elif self._asked_by_candidate(caller):
                    self._violation(event, "tb_frame read by the test")
            elif name in {"gi_frame", "gi_code", "cr_frame", "cr_code", "ag_frame", "ag_code"}:
                self._violation(event, name)


guard = Guard()
sys.addaudithook(guard.hook)


# --------------------------------------------------------------------------- pytest plugin

_SKIP_TYPES = (_pytest.outcomes.Skipped,)
_XFAIL_TYPES = (_pytest.outcomes.XFailed,)


class OutcomePlugin:
    """Records outcomes before pytest builds its report, so a reporting crash loses nothing."""

    def __init__(self):
        self.collected = 0
        self.collect_errors = []
        self.items = {}
        self.markers = set()

    def pytest_collectreport(self, report):
        if report.failed:
            self.collect_errors.append(report.nodeid)

    def pytest_collection_modifyitems(self, items):
        self.collected = len(items)
        for item in items:
            self.items.setdefault(item.nodeid, {})
            for mark in item.iter_markers():
                self.markers.add(mark.name)

    # The guard is armed only while candidate code can run: collection (the test module is
    # imported) and each test's setup/call/teardown. pytest's own start-up is not policed.
    @pytest.hookimpl(hookwrapper=True)
    def pytest_collection(self, session):
        guard.armed = True
        try:
            yield
        finally:
            guard.armed = False

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(self, item, nextitem):
        guard.armed = True
        try:
            yield
        finally:
            guard.armed = False

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        if call.excinfo is None:
            status = "passed"
        elif isinstance(call.excinfo.value, _XFAIL_TYPES):
            status = "xfailed"
        elif isinstance(call.excinfo.value, _SKIP_TYPES):
            status = "skipped"
        else:
            status = "failed"
        self.items.setdefault(item.nodeid, {})[call.when] = {
            "status": status,
            "exc_type": None if call.excinfo is None else call.excinfo.typename,
        }
        guard.suspended += 1  # pytest's own failure formatting may walk metric frames
        try:
            yield
        finally:
            guard.suspended -= 1


def hide_runner():
    """Put an empty module in the runner's place, so ``sys.modules`` does not lead to it."""
    sys.modules["__main__"] = types.ModuleType("__main__")


def main():
    plugin = OutcomePlugin()
    hide_runner()
    args = [
        os.path.join(RUN_DIR, "test_candidate.py"),
        "-q",
        "-c", os.path.join(RUN_DIR, "pytest.ini"),
        "--rootdir", RUN_DIR,
        "-p", "no:cacheprovider",
        "-p", "no:stepwise",
        "-p", "no:faulthandler",
        "--basetemp", os.path.join(RUN_DIR, "tmp"),
        "--tb=line",
        "-s",
        "--no-header",
        "-W", "ignore",
    ]
    try:
        exit_code = int(pytest.main(args, plugins=[plugin]))
        crash = None
    except BaseException as exc:  # noqa: BLE001 - report every way the run can end
        exit_code = None
        crash = type(exc).__name__
    guard.armed = False
    record = {
        "nonce": cfg["nonce"],
        "exit_code": exit_code,
        "crash": crash,
        "collected": plugin.collected,
        "collect_errors": plugin.collect_errors,
        "items": plugin.items,
        "markers": sorted(plugin.markers),
        "violations": guard.violations,
    }
    result_stream.write(json.dumps(record) + "\n")
    result_stream.flush()
    os._exit(0)


main()
