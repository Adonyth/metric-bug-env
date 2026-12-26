"""The hidden variants, and among them the decoys: further wrong implementations that a test
must also fail on.

Why: without them, a test could paste the shown buggy code and assert only that the module
*differs* from it on one bug-triggering input. That separates the buggy variant from the
correct ones without ever saying what the right answer is.

A decoy is built from the shown and the correct implementation of the same seed. It is

- wrong exactly where the shown implementation is wrong, so a test that pins the correct
  value on a bug-triggering input fails on the decoy as well;
- equal to the correct implementation everywhere else;
- different from the shown implementation where that one is wrong, so "differs from the
  shown code" passes on it, and the test scores 0.

There are two per seed. ``toward`` errs on the same side of the correct value as the shown
bug, ``away`` errs on the other side. Together they also stop a test that only guesses a
direction ("smaller than what the shown code returns") or a loose range.

**Every variant has the same shell.** A decoy needs two implementations, and a test can notice
that one ran twice: twice the warnings, twice the uses of an argument, a deeper call stack. It
could then fail on purpose on a decoy and otherwise assert only a difference. So the shown and
the correct variants are built like the decoys. Each runs a first and a second implementation
in the body of the target function; what differs is which one comes first and what happens to
the result. Spotting the shell says nothing about the variant.

The module has no extra names and the function has no closure (``checks.fingerprint``). A seed
whose target is a class has no shell: it ships hand-written ``decoy_toward.py`` and
``decoy_away.py`` files, which are ordinary code like its other variants.
"""

from __future__ import annotations

import ast
import copy
import inspect
import textwrap
from functools import cache

from metric_bug_env.seeds import Seed

SIDES = {"toward": 1.0, "away": -1.0}


def blend(good, bad, side):
    """``good`` where it agrees with ``bad``; elsewhere a value on the given side of ``good``.

    The offset is three times the shown error, capped so that the decoy stays plausible. The
    cap is half the correct value, but at least half the shown error (or 0.5 for a larger
    error): with a cap proportional to the correct value alone, a decoy of a result near 0
    would be right, and a test asserting that result would wrongly score 0. The result has the
    type and dtype of the original, so a test cannot tell a decoy by those.
    """
    import numpy as np

    def like(values, original):
        if isinstance(original, (np.ndarray, np.generic)):
            values = np.asarray(values, dtype=np.result_type(original.dtype, np.float16))
            return values if isinstance(original, np.ndarray) else values[()]
        return float(values)

    if isinstance(good, dict) and isinstance(bad, dict):
        return {k: blend(good.get(k, v), v, side) for k, v in bad.items()}
    if isinstance(good, (list, tuple)) and type(good) is type(bad) and len(good) == len(bad):
        return type(good)(blend(g, b, side) for g, b in zip(good, bad))
    try:
        g, b = np.asarray(good, dtype=float), np.asarray(bad, dtype=float)
    except (TypeError, ValueError):
        return bad
    with np.errstate(all="ignore"):
        if g.shape != b.shape:
            # Wrong shape is part of the shown error: keep that shape, change the values.
            return like(b + side * np.where(b != 0, 0.5 * np.abs(b), 1.0), bad)
        both = np.isfinite(g) & np.isfinite(b)
        same = (g == b) | (np.isnan(g) & np.isnan(b))
        same = same | (both & (np.abs(g - b) <= 1e-12 * np.maximum(np.abs(g), np.abs(b))))
        if same.all():
            return good
        error = np.abs(b - g)
        cap = np.maximum(0.5 * np.abs(g), 0.5 * np.minimum(error, 1.0))
        step = np.sign(b - g) * np.minimum(3.0 * error, cap)
        # One side is nan or inf: move away from whichever value is finite.
        base = np.where(np.isfinite(g), g, b)
        jump = base + side * np.where(base != 0, 0.5 * np.abs(base), 1.0)
        return like(np.where(same, g, np.where(both, g + side * step, jump)), good)


def freeze(value):
    """A plain copy of an argument. An unusual object is read here, once, and never again."""
    import numpy as np

    if value is None or type(value) in (bool, int, float, complex, str, bytes):
        return value
    if type(value) in (list, tuple):
        return type(value)([freeze(v) for v in value])
    if type(value) is dict:
        return {k: freeze(v) for k, v in value.items()}
    if hasattr(value, "__next__"):
        return [freeze(v) for v in value]
    plain = np.array(value)
    if plain.dtype == object:
        plain = plain.astype(float)
    return plain if isinstance(value, np.ndarray) else plain[()]


def lost(value):
    """The shape of ``value`` with nothing in it: stands for a result that could not be computed."""
    import numpy as np

    if isinstance(value, dict):
        return {k: lost(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)([lost(v) for v in value])
    return np.full(np.shape(value), np.nan)


def shell(first, second, args, side):
    """The result of ``first`` for side 0, otherwise a decoy made from both results.

    Whatever the side, the same steps run on the same values, and only ``first`` can be heard:
    warnings and errors of ``second`` stay inside. Running out of stack or memory is the
    exception, because that must look the same in every variant too.
    """
    import warnings

    import numpy as np

    args = freeze(args)
    result = first(*freeze(args))
    try:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            changed = blend(result, second(*freeze(args)), side or 1.0)
    except (RecursionError, MemoryError):
        raise
    except Exception:
        changed = blend(result, lost(result), side or 1.0)
    return changed if side else result


def _target(tree: ast.Module, name: str) -> ast.stmt:
    return next(n for n in tree.body if getattr(n, "name", None) == name)


def _without_docstring(fn: ast.FunctionDef) -> ast.FunctionDef:
    fn = copy.deepcopy(fn)
    if ast.get_docstring(fn) is not None:
        fn.body = fn.body[1:] or [ast.Pass()]
    return fn


def _nested(helper) -> ast.FunctionDef:
    return _without_docstring(ast.parse(textwrap.dedent(inspect.getsource(helper))).body[0])


def _in_shell(first: str, second: str, target_name: str, side: float) -> str:
    """The module ``first`` with its target rebuilt to run the target of ``second`` as well."""
    tree = ast.parse(first)
    target = _target(tree, target_name)
    if not isinstance(target, ast.FunctionDef):
        raise ValueError(f"{target_name} is not a function")
    if target.args.vararg or target.args.kwarg or target.args.kwonlyargs or target.args.posonlyargs:
        raise ValueError(f"{target_name}: only plain parameters are supported")
    a, b = _without_docstring(target), _without_docstring(_target(ast.parse(second), target_name))
    a.name, b.name = "first_impl", "second_impl"
    params = ", ".join(a.arg for a in target.args.args)
    call = ast.parse(f"return shell(first_impl, second_impl, ({params},), {side!r})").body
    target.body = [a, b, *map(_nested, (freeze, lost, blend, shell)), *call]
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n"


def _check_only_target_differs(seed: Seed) -> None:
    """The two implementations of a decoy share one module, so its other parts must agree."""
    good, bad = ast.parse(seed.correct_a), ast.parse(seed.shown)
    differing = [
        getattr(g, "name", type(g).__name__)
        for g, b in zip(good.body, bad.body, strict=True)
        if ast.dump(g) != ast.dump(b)
    ]
    if differing != [seed.target]:
        raise ValueError(f"seed {seed.id}: cannot build decoys automatically (differs in {differing})")


@cache
def variants_for(seed: Seed) -> tuple[tuple[str, str, str], ...]:
    """(kind, name, module source) of the shown bug and the correct variants, as they are run."""
    shown, a, b = seed.shown, seed.correct_a, seed.correct_b
    if not seed.decoys:
        _check_only_target_differs(seed)
        shown, a, b = (
            _in_shell(shown, a, seed.target, 0.0),
            _in_shell(a, shown, seed.target, 0.0),
            _in_shell(b, b, seed.target, 0.0),  # written independently, so it brings its own second
        )
    return (("buggy", "buggy", shown), ("correct", "correct_a", a), ("correct", "correct_b", b))


@cache
def decoys_for(seed: Seed) -> tuple[tuple[str, str], ...]:
    """(name, module source) of the seed's decoys."""
    if seed.decoys:
        return seed.decoys
    _check_only_target_differs(seed)
    return tuple((name, _in_shell(seed.correct_a, seed.shown, seed.target, side)) for name, side in SIDES.items())
