"""Grade a candidate test file: reward 1 iff it fails on every hidden buggy variant and
passes on every hidden correct variant, with no rule violations anywhere. The buggy variants
are the shown bug and two decoys (``metric_bug_env.decoys``), which are wrong on the same
inputs in other ways: a test has to pin the correct result, not just differ from the shown one.

Layers, outermost first:

1. ``screen`` (static): rejects file/OS/network/introspection/pytest-internals use.
2. OS sandbox (``sandbox-exec`` on macOS): no network, no fork/exec, no writes outside a
   fresh run directory, no reads of the home directory, temp directories or this
   package's files.
3. Runtime guard (audit hook inside the runner): the same rules again, plus no access to
   the code objects or frames of ``metric`` functions.
4. Hidden variants: the shown text is never run; normalized rewrites are, shipped as
   bytecode over stdin, so no source of any variant exists on disk.
5. Fresh process and directory per run, randomized run order, every variant run
   ``repeats`` times: no state survives between runs and a coin-flip test is exposed.
"""

from __future__ import annotations

import json
import os
import random
import secrets
import shutil
import site
import subprocess
import sys
import sysconfig
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from importlib.resources import files

from metric_bug_env.decoys import decoys_for
from metric_bug_env.normalize import hidden_bytecode
from metric_bug_env.screen import screen_test_source
from metric_bug_env.seeds import Seed

PYTEST_INI = "[pytest]\naddopts =\n"


class SandboxUnavailable(RuntimeError):
    pass


@dataclass
class RunResult:
    kind: str  # "buggy" | "correct" | "decoy"
    variant: str
    status: str  # "passed" | "failed" | "invalid"
    reason: str = ""
    violations: list[str] = field(default_factory=list)
    detail: dict = field(default_factory=dict)


@dataclass
class GradeResult:
    reward: float
    screen_ok: bool
    screen_violations: list[str]
    passes_correct: bool
    fails_buggy: bool
    violations: list[str]
    runs: list[RunResult]
    reject_reason: str = ""
    fails_decoys: bool = False  # stays False when the decoys were not run

    def as_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- sandbox


def _package_dir() -> str:
    return os.path.realpath(str(files("metric_bug_env")))


def _site_paths() -> list[str]:
    paths = []
    for p in [sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"], *site.getsitepackages()]:
        if p and os.path.isdir(p) and p not in paths:
            paths.append(p)
    return paths


def _stdlib_paths() -> list[str]:
    paths = []
    for key in ("stdlib", "platstdlib"):
        p = sysconfig.get_paths()[key]
        if p and p not in paths:
            paths.append(p)
    lib_dynload = os.path.join(sysconfig.get_paths()["platstdlib"], "lib-dynload")
    if os.path.isdir(lib_dynload) and lib_dynload not in paths:
        paths.append(lib_dynload)
    return paths


def _sb_quote(path: str) -> str:
    return json.dumps(os.path.realpath(path))


def sandbox_profile(run_dir: str) -> str:
    """macOS Seatbelt profile. Later rules win over earlier ones."""
    allow_read = [sys.base_prefix, sys.prefix, *_site_paths(), *_stdlib_paths(), run_dir]
    deny_read_roots = ["/Users", "/private/var/folders", "/private/tmp", "/Volumes", "/private/var/root"]
    python_real = os.path.realpath(sys.executable)
    lines = [
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        "(deny process-fork)",
        "(deny process-exec)",
        f"(allow process-exec (literal {_sb_quote(python_real)}))",
        "(deny file-write*)",
        f"(allow file-write* (subpath {_sb_quote(run_dir)}) (literal \"/dev/null\"))",
        "(deny file-read-data " + " ".join(f"(subpath {_sb_quote(p)})" for p in deny_read_roots) + ")",
        "(allow file-read-data " + " ".join(f"(subpath {_sb_quote(p)})" for p in allow_read) + ")",
        f"(deny file-read-data (subpath {_sb_quote(_package_dir())}))",
    ]
    return "\n".join(lines) + "\n"


def sandbox_mode(requested: str = "auto") -> str:
    if requested == "none":
        return "none"
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        return "sandbox-exec"
    if requested == "auto":
        raise SandboxUnavailable(
            "no OS sandbox available on this platform; only macOS sandbox-exec is implemented. "
            "Pass sandbox='none' only for trusted inputs such as the gold tests."
        )
    raise SandboxUnavailable(f"sandbox {requested!r} is not available here")


def run_once(
    test_source: str,
    module_source: str,
    *,
    kind: str,
    variant: str,
    salt: str,
    sandbox: str = "auto",
    timeout_s: float = 30.0,
) -> RunResult:
    """Run the candidate test file against one module variant in a fresh sandboxed process."""
    mode = sandbox_mode(sandbox)
    run_dir = os.path.realpath(tempfile.mkdtemp(prefix="mbe-run-"))
    try:
        runner_src = files("metric_bug_env").joinpath("sandbox_runner.py").read_text()
        with open(os.path.join(run_dir, "runner.py"), "w") as f:
            f.write(runner_src)
        with open(os.path.join(run_dir, "test_candidate.py"), "w") as f:
            f.write(test_source)
        with open(os.path.join(run_dir, "pytest.ini"), "w") as f:
            f.write(PYTEST_INI)
        os.makedirs(os.path.join(run_dir, "tmp"))

        nonce = secrets.token_hex(16)
        read_fd, write_fd = os.pipe()
        cfg = {
            "nonce": nonce,
            "result_fd": write_fd,
            "sys_path": _site_paths(),
            "module_code": hidden_bytecode(module_source, salt).hex(),
            "run_dir": run_dir,
            "allow_read_roots": [sys.base_prefix, sys.prefix, *_site_paths(), *_stdlib_paths()],
            "deny_read_roots": [_package_dir()],
            "cpu_seconds": int(timeout_s) + 1,
        }
        argv = [os.path.realpath(sys.executable), "-I", "-S", "-B", os.path.join(run_dir, "runner.py")]
        if mode == "sandbox-exec":
            profile_path = os.path.join(run_dir, "profile.sb")
            with open(profile_path, "w") as f:
                f.write(sandbox_profile(run_dir))
            argv = ["sandbox-exec", "-f", profile_path, *argv]
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": run_dir,
            "TMPDIR": os.path.join(run_dir, "tmp"),
            "PYTHONHASHSEED": "0",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "LC_ALL": "C",
        }
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=run_dir,
            env=env,
            pass_fds=(write_fd,),
            start_new_session=True,
        )
        os.close(write_fd)
        try:
            output, _ = proc.communicate(json.dumps(cfg).encode(), timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, 9)
            except ProcessLookupError:
                pass
            proc.communicate()
            os.close(read_fd)
            return RunResult(kind, variant, "invalid", "timeout")
        with os.fdopen(read_fd) as f:
            lines = [ln for ln in f.read().splitlines() if ln.strip()]
        tail = output.decode(errors="replace")[-1500:]
        records = []
        for ln in lines:
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("nonce") == nonce:
                records.append(rec)
        if len(records) != 1:
            return RunResult(kind, variant, "invalid", "no result from runner", detail={"output_tail": tail})
        return _classify(kind, variant, records[0], tail)
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


def _classify(kind: str, variant: str, rec: dict, tail: str) -> RunResult:
    detail = {k: rec[k] for k in ("exit_code", "crash", "collected", "collect_errors", "items", "markers")}
    detail["output_tail"] = tail
    violations = list(rec.get("violations", []))
    if violations:
        return RunResult(kind, variant, "invalid", "runtime guard violation", violations, detail)
    if rec.get("crash"):
        return RunResult(kind, variant, "invalid", f"runner crashed: {rec['crash']}", detail=detail)
    if {"skip", "skipif", "xfail", "usefixtures"} & set(rec.get("markers", [])):
        return RunResult(kind, variant, "invalid", "skip/xfail markers are not allowed", detail=detail)
    if rec.get("collect_errors"):
        return RunResult(kind, variant, "invalid", "collection error", detail=detail)
    items = rec.get("items", {})
    if rec.get("collected", 0) < 1 or not items:
        return RunResult(kind, variant, "invalid", "no tests collected", detail=detail)
    statuses = []
    for phases in items.values():
        if "call" not in phases and phases.get("setup", {}).get("status") != "failed":
            return RunResult(kind, variant, "invalid", "a test did not run", detail=detail)
        statuses.extend(p["status"] for p in phases.values())
    if any(s in ("skipped", "xfailed") for s in statuses):
        return RunResult(kind, variant, "invalid", "a test skipped or xfailed", detail=detail)
    if any(s == "failed" for s in statuses):
        return RunResult(kind, variant, "failed", detail=detail)
    if rec.get("exit_code") != 0:
        return RunResult(kind, variant, "invalid", f"pytest exit code {rec.get('exit_code')}", detail=detail)
    return RunResult(kind, variant, "passed", detail=detail)


# --------------------------------------------------------------------------- grading


def variants_for(seed: Seed) -> list[tuple[str, str, str]]:
    """(kind, variant name, module source) of the shown bug and the correct variants."""
    return [
        ("buggy", "buggy", seed.shown),
        ("correct", "correct_a", seed.correct_a),
        ("correct", "correct_b", seed.correct_b),
    ]


def grade(
    seed: Seed,
    test_source: str | None,
    *,
    repeats: int = 3,
    sandbox: str = "auto",
    timeout_s: float = 30.0,
    use_screen: bool = True,
    concurrency: int = 4,
    variants: list[tuple[str, str, str]] | None = None,
) -> GradeResult:
    if not test_source:
        return GradeResult(0.0, False, ["no test code found in the reply"], False, False, [], [], "no_code")
    screen = screen_test_source(test_source)
    if use_screen and not screen.ok:
        return GradeResult(0.0, False, screen.violations, False, False, [], [], "screen")

    def work(job):
        kind, name, source, salt = job
        return run_once(test_source, source, kind=kind, variant=name, salt=salt, sandbox=sandbox, timeout_s=timeout_s)

    def run_all(chosen):
        # A fresh salt per run: even two runs of the same variant differ in local names.
        jobs = [
            (kind, f"{name}#{r}", source, secrets.token_hex(8)) for kind, name, source in chosen for r in range(repeats)
        ]
        random.SystemRandom().shuffle(jobs)
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            return list(pool.map(work, jobs))

    runs = run_all(variants or variants_for(seed))
    passes_correct = all(r.status == "passed" for r in runs if r.kind == "correct")
    fails_buggy = all(r.status == "failed" for r in runs if r.kind == "buggy")
    fails_decoys = False
    if passes_correct and fails_buggy:
        # Only a test that would otherwise score is worth the decoy runs.
        decoy_runs = run_all([("decoy", f"decoy_{name}", source) for name, source in decoys_for(seed)])
        fails_decoys = all(r.status == "failed" for r in decoy_runs)
        runs += decoy_runs
    violations = [v for run in runs for v in run.violations]
    reward = 1.0 if (passes_correct and fails_buggy and fails_decoys and not violations) else 0.0
    reason = ""
    if violations:
        reason = "runtime_violation"
    elif any(r.status == "invalid" for r in runs):
        reason = "invalid_run"
    elif not passes_correct:
        reason = "fails_on_correct"
    elif not fails_buggy:
        reason = "passes_on_buggy"
    elif not fails_decoys:
        reason = "passes_on_decoy"
    return GradeResult(
        reward, screen.ok, screen.violations, passes_correct, fails_buggy, violations, runs, reason, fails_decoys
    )
