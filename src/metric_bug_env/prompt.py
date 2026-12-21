"""Prompt shown to the model, and extraction of the test file from its reply."""

from __future__ import annotations

import ast
import re

from metric_bug_env.seeds import Seed

SYSTEM_PROMPT = (
    "You are a careful test engineer for scientific machine-learning code. You write small, "
    "deterministic pytest tests that pin down numerical behaviour from a specification."
)

PROMPT_TEMPLATE = """\
The Python module `metric` below implements `{target}` according to the specification. \
The implementation has a silent bug: it runs without errors but returns wrong values for \
some inputs.

Write a pytest test file that FAILS on this implementation and PASSES on any correct \
implementation of the specification.

Rules:
- Import what you test from the module, e.g. `from metric import {target}`.
- Allowed imports: pytest, numpy, math, itertools, functools, fractions, random, statistics, metric.
- Test behaviour through the public API only. Do not read files, use the network or the OS, \
or inspect source code, bytecode, frames or dunder attributes; test files that do are rejected.
- The correct implementation you are graded against is written differently from the code \
below, so compare numbers with a tolerance (for example `numpy.allclose`), not with `==`.
- Assert the correct results. The test is also run against other wrong implementations, so checking \
only that the output differs from the code below, or lies on one side of it, scores nothing.
- Make the test deterministic (seed any randomness). Do not skip or xfail tests.
- Reply with exactly one ```python code block containing the complete test file.

## Specification

{spec}

## Implementation (`metric.py`)

```python
{shown}```
"""

_BLOCK = re.compile(r"```[ \t]*(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def build_prompt(seed: Seed) -> str:
    return PROMPT_TEMPLATE.format(target=seed.target, spec=seed.spec.strip(), shown=seed.shown)


def _is_main_guard(node: ast.stmt) -> bool:
    test = getattr(node, "test", None)
    return (
        isinstance(node, ast.If)
        and isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "__name__"
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
        and len(test.comparators) == 1
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value == "__main__"
    )


def strip_main_guard(source: str) -> str:
    """Cut top-level ``if __name__ == "__main__":`` blocks out of the file.

    Under pytest the module is imported as ``test_candidate``, so such a block is dead
    code; models add it out of habit. Removing it (rather than rejecting the file for
    using a dunder name) keeps the screen strict about everything that can run.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    lines = source.splitlines(keepends=True)
    for node in reversed(tree.body):
        if _is_main_guard(node):
            del lines[node.lineno - 1 : node.end_lineno]
    return "".join(lines)


def extract_test(reply: str | None) -> str | None:
    """The last fenced code block that defines a test function, main guard removed."""
    if not reply:
        return None
    blocks = [b for b in _BLOCK.findall(reply) if re.search(r"^\s*def test", b, re.MULTILINE)]
    return strip_main_guard(blocks[-1]) if blocks else None
