"""Trusted-side checks on seeds (never run on model output)."""

from __future__ import annotations

import inspect
import types

from metric_bug_env.normalize import compile_hidden


def load_variant(source: str, salt: str = "check") -> types.ModuleType:
    module = types.ModuleType("metric")
    exec(compile_hidden(source, salt), module.__dict__)
    return module


def _describe(obj) -> object:
    if inspect.isfunction(obj):
        return (
            "function",
            str(inspect.signature(obj)),
            obj.__defaults__,
            obj.__kwdefaults__,
            obj.__doc__,
            obj.__qualname__,
            obj.__code__.co_firstlineno,
            obj.__code__.co_filename,
        )
    if inspect.isclass(obj):
        members = {
            name: _describe(value)
            for name, value in vars(obj).items()
            if name not in {"__dict__", "__weakref__"}
        }
        return ("class", obj.__qualname__, obj.__doc__, tuple(sorted(members.items(), key=lambda kv: kv[0])))
    if inspect.ismodule(obj):
        return ("module", obj.__name__)
    return ("value", repr(obj))


def fingerprint(source: str) -> dict:
    """Everything a test could observe about a module without calling into it."""
    module = load_variant(source)
    names = sorted(n for n in vars(module) if n != "__builtins__")
    return {name: _describe(getattr(module, name)) for name in names}


def fingerprint_mismatches(sources: dict[str, str]) -> list[str]:
    prints = {name: fingerprint(src) for name, src in sources.items()}
    reference_name, reference = next(iter(prints.items()))
    problems = []
    for name, fp in prints.items():
        if fp.keys() != reference.keys():
            problems.append(f"{name}: module names differ from {reference_name}: {sorted(fp.keys() ^ reference.keys())}")
            continue
        for key in fp:
            if fp[key] != reference[key]:
                problems.append(f"{name}: {key} differs from {reference_name}")
    return problems
