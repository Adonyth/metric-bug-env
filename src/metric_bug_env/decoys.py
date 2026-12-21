"""Decoy variants: further wrong implementations that a test must also fail on.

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

Both implementations sit inside the body of the target function, so the module has no extra
names and the function has no closure: from outside, a decoy looks like any other variant
(``checks.fingerprint``). A seed whose target is a class ships hand-written ``decoy_toward.py``
and ``decoy_away.py`` files instead.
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


def _target(tree: ast.Module, name: str) -> ast.stmt:
    return next(n for n in tree.body if getattr(n, "name", None) == name)


def _without_docstring(fn: ast.FunctionDef) -> ast.FunctionDef:
    fn = copy.deepcopy(fn)
    if ast.get_docstring(fn) is not None:
        fn.body = fn.body[1:] or [ast.Pass()]
    return fn


def _build(seed: Seed, side: float) -> str:
    good_tree, bad_tree = ast.parse(seed.correct_a), ast.parse(seed.shown)
    differing = [
        getattr(g, "name", type(g).__name__)
        for g, b in zip(good_tree.body, bad_tree.body, strict=True)
        if ast.dump(g) != ast.dump(b)
    ]
    target = _target(good_tree, seed.target)
    if differing != [seed.target] or not isinstance(target, ast.FunctionDef):
        raise ValueError(f"seed {seed.id}: cannot build decoys automatically (differs in {differing})")
    if target.args.vararg or target.args.kwarg or target.args.kwonlyargs or target.args.posonlyargs:
        raise ValueError(f"seed {seed.id}: only plain parameters are supported")

    good, bad = _without_docstring(target), _without_docstring(_target(bad_tree, seed.target))
    good.name, bad.name = "good_impl", "bad_impl"
    params = [a.arg for a in target.args.args]
    call = ", ".join(params)
    # An iterator argument must survive being read by both implementations.
    head = ast.parse("\n".join(f"{p} = list({p}) if hasattr({p}, '__next__') else {p}" for p in params)).body
    tail = ast.parse(f"return blend(good_impl({call}), bad_impl({call}), {side!r})").body
    blend_def = _without_docstring(ast.parse(textwrap.dedent(inspect.getsource(blend))).body[0])
    target.body = [*head, good, bad, blend_def, *tail]
    return ast.unparse(ast.fix_missing_locations(good_tree)) + "\n"


@cache
def decoys_for(seed: Seed) -> tuple[tuple[str, str], ...]:
    """(name, module source) of the seed's decoys."""
    if seed.decoys:
        return seed.decoys
    return tuple((name, _build(seed, side)) for name, side in SIDES.items())
