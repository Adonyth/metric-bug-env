"""Turn a seed module into the hidden variant that grading actually imports.

Why: the model sees ``shown.py``. If grading imported that exact text, a test could
fingerprint the shown code (its source, bytecode, line numbers or docstrings) instead of
testing behaviour, and "fail on the shown text, pass on anything else" would score.

Every module that grading imports, buggy or correct, goes through the same pipeline:

1. docstrings are removed (``__doc__`` is ``None`` everywhere);
2. function-local variables are renamed with a salted hash (so the bytecode's
   ``co_varnames`` differ from the shown text);
3. the AST is unparsed (so formatting and comments are gone);
4. every AST node gets line number 1 and column 0 before compiling (so tracebacks and
   ``co_firstlineno`` carry no layout information).

The result is shipped to the sandbox as marshalled bytecode, never as source.
"""

from __future__ import annotations

import ast
import hashlib
import marshal

MODULE_NAME = "metric"
MODULE_FILENAME = "metric.py"


def _strip_docstrings(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                body.pop(0)
                if not body:
                    body.append(ast.Pass())


def _function_locals(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    params = {a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs}
    if fn.args.vararg:
        params.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        params.add(fn.args.kwarg.arg)
    declared: set[str] = set()
    assigned: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            declared.update(node.names)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            assigned.add(node.id)
    return assigned - params - declared


class _Renamer(ast.NodeTransformer):
    def __init__(self, mapping: dict[str, str]):
        self.mapping = mapping

    def visit_Name(self, node: ast.Name) -> ast.Name:
        if node.id in self.mapping:
            node.id = self.mapping[node.id]
        return node


def _rename_locals(tree: ast.Module, salt: str) -> None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            local_names = _function_locals(node)
            mapping = {
                name: "_v" + hashlib.sha256(f"{salt}:{node.name}:{name}".encode()).hexdigest()[:8]
                for name in sorted(local_names)
            }
            for stmt in node.body:
                _Renamer(mapping).visit(stmt)


def normalize_source(source: str, salt: str) -> str:
    """Return the normalized text of ``source`` (docstrings stripped, locals renamed)."""
    tree = ast.parse(source)
    _strip_docstrings(tree)
    _rename_locals(tree, salt)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


def compile_hidden(source: str, salt: str):
    """Compile the normalized module with every node on line 1."""
    tree = ast.parse(normalize_source(source, salt))
    for node in ast.walk(tree):
        if "lineno" in node._attributes:
            node.lineno = 1
            node.end_lineno = 1
            node.col_offset = 0
            node.end_col_offset = 0
    return compile(tree, MODULE_FILENAME, "exec", dont_inherit=True)


def hidden_bytecode(source: str, salt: str) -> bytes:
    return marshal.dumps(compile_hidden(source, salt))
