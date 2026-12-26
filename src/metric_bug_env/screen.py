"""Static screen for a candidate test file (first of several layers, not the only one).

The screen rejects test files that reach for anything other than the public behaviour of
``metric``: file/OS/network access, introspection of code or frames, dynamic attribute
access, pytest internals, skip/xfail, and hook definitions. It is deliberately strict; a
legitimate behavioural test never needs any of these. It is also bypassable in principle
(Python is dynamic), which is why the sandbox runner enforces the important rules again at
run time and the OS sandbox enforces file and network isolation underneath both.
"""

from __future__ import annotations

import ast
import re
import sys
from dataclasses import dataclass

ALLOWED_IMPORTS = {
    "pytest",
    "numpy",
    "numpy.testing",
    "math",
    "itertools",
    "functools",
    "fractions",
    "random",
    "statistics",
    "metric",
}

BANNED_NAMES = {
    # dynamic code and namespaces
    "eval", "exec", "compile", "globals", "locals", "vars", "dir", "help",
    "getattr", "setattr", "delattr", "breakpoint", "input", "memoryview",
    # files
    "open",
    # process-specific values that make a test nondeterministic across runs
    "id", "hash",
    # pytest fixtures that expose config, plugins, paths or patching of arbitrary modules
    "request", "pytestconfig", "pytester", "testdir", "monkeypatch", "cache",
    "doctest_namespace", "record_property", "record_testsuite_property",
    "record_xml_attribute",
}

BANNED_ATTRS = {
    # pytest escape hatches
    "importorskip", "skip", "skipif", "xfail", "register_assert_rewrite",
    "MonkeyPatch", "Pytester", "Config", "main", "console_main",
    "traceback", "frame", "raw", "getrepr", "config", "session", "pluginmanager",
    "getfixturevalue", "node",
    # numpy file / raw-memory / build surface
    "ctypeslib", "lib", "f2py", "distutils", "load", "save", "savez",
    "savez_compressed", "savetxt", "loadtxt", "genfromtxt", "fromfile", "tofile",
    "memmap", "DataSource", "frombuffer", "show_config", "info", "source",
    "lookfor", "as_strided", "extbuild",
    # ways to run code or look up an attribute by a string, which no check of names can see
    "modules", "attrgetter", "methodcaller", "runstring", "rundocs", "measure", "tb",
    "wraps", "update_wrapper", "decorate_methods",
    # random sources seeded from the OS (the runner pins the unseeded entry points it can)
    "SystemRandom", "PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64", "SeedSequence",
    "BitGenerator", "Generator",
}

# Other modules are within reach of an allowed one (``fractions.sys``, ``np.ma.core.inspect``),
# and from there the runner itself. A few standard modules share their name with an ordinary
# function or method, such as ``x.copy()`` and ``np.select``.
MODULE_ATTRS = sys.stdlib_module_names - {
    "array", "bisect", "copy", "fractions", "functools", "graphlib", "itertools", "math",
    "random", "select", "statistics", "test", "trace",
}

# Attributes a test may set on something that is not its own object.
SETTABLE_ATTRS = {"writeable", "shape"}

ALLOWED_PYTEST_ATTRS = {"raises", "approx", "mark", "param", "fixture", "fail", "warns"}
ALLOWED_MARKS = {"parametrize"}

_DUNDER = re.compile(r"^__\w+__$")
_INTROSPECTION_ATTR = re.compile(r"^(f|co|tb|gi|cr|ag)_\w+$")


@dataclass
class ScreenResult:
    ok: bool
    violations: list[str]


def _names_in(node: ast.AST):
    """Yield (identifier, where) for every identifier the node introduces or uses."""
    if isinstance(node, ast.Name):
        yield node.id, "name"
    elif isinstance(node, ast.Attribute):
        yield node.attr, "attribute"
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        yield node.name, "definition"
    elif isinstance(node, ast.arg):
        yield node.arg, "argument"
    elif isinstance(node, ast.alias):
        yield node.name, "import"
        if node.asname:
            yield node.asname, "import alias"
    elif isinstance(node, ast.keyword) and node.arg:
        yield node.arg, "keyword"
    elif isinstance(node, ast.MatchClass):  # ``case object(sys=x)`` reads the attribute ``sys``
        for name in node.kwd_attrs:
            yield name, "attribute"
    elif isinstance(node, (ast.Global, ast.Nonlocal)):
        for name in node.names:
            yield name, "declaration"


def screen_test_source(source: str) -> ScreenResult:
    violations: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return ScreenResult(False, [f"syntax error: {exc.msg} (line {exc.lineno})"])

    pytest_aliases = {"pytest"}
    has_test = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    violations.append(f"import of {alias.name!r} is not allowed")
                if alias.name == "pytest" and alias.asname:
                    pytest_aliases.add(alias.asname)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level or module not in ALLOWED_IMPORTS:
                violations.append(f"import from {module!r} is not allowed")
            if module == "pytest":
                for alias in node.names:
                    if alias.name not in ALLOWED_PYTEST_ATTRS:
                        violations.append(f"pytest.{alias.name} is not allowed")
            for alias in node.names:
                if alias.name == "*":
                    violations.append("star imports are not allowed")

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            has_test = True

        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id in pytest_aliases and node.attr not in ALLOWED_PYTEST_ATTRS:
                violations.append(f"pytest.{node.attr} is not allowed")
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "mark"
            and node.attr not in ALLOWED_MARKS
        ):
            violations.append(f"marker {node.attr!r} is not allowed")

        # Attributes of the test's own classes may have any name.
        own = isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in ("self", "cls")
        # Replacing a function of numpy or pytest would let a test watch the metric at work.
        if isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load) and not own:
            if node.attr not in SETTABLE_ATTRS:
                violations.append(f"setting attribute {node.attr!r} is not allowed")

        for ident, where in _names_in(node):
            for part in ident.split("."):
                if _DUNDER.match(part):
                    violations.append(f"dunder {where} {part!r} is not allowed")
                elif part in BANNED_NAMES and where != "keyword":
                    violations.append(f"{where} {part!r} is not allowed")
                elif where in ("attribute", "import") and (
                    part in BANNED_ATTRS
                    or _INTROSPECTION_ATTR.match(part)
                    or (not own and (part in MODULE_ATTRS or part.startswith("_")))
                ):
                    violations.append(f"{where} {part!r} is not allowed")
                elif part.startswith("pytest_"):
                    violations.append(f"pytest hook or plugin name {part!r} is not allowed")

    if not has_test:
        violations.append("no test function (name starting with 'test') found")

    # de-duplicate, keep order
    seen: set[str] = set()
    unique = [v for v in violations if not (v in seen or seen.add(v))]
    return ScreenResult(not unique, unique)
