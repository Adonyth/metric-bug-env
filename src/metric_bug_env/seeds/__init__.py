"""Seed bugs: one directory per seed, loaded from package data.

Each seed directory holds:

- ``meta.toml``        id, target, bug class, difficulty, origin, one-line summary
- ``spec.md``          the specification shown to the model
- ``shown.py``         the buggy module shown to the model (imported as ``metric``)
- ``correct_a.py``     hidden: the minimal fix of ``shown.py``
- ``correct_b.py``     hidden: an independently written correct implementation
- ``reference_test.py`` hidden: a gold test, used by ``validate`` and the mutation check
- ``decoy_*.py``       hidden, optional: hand-written decoys, for targets that
                       ``metric_bug_env.decoys`` cannot generate them for (classes)

The model only ever sees ``spec.md`` and ``shown.py``. Grading never runs the shown text
itself: it runs normalized rewrites of it (see ``metric_bug_env.normalize``).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

BUG_CLASSES = (
    "param_dropped",
    "accumulator_overwrite",
    "wrong_reduction_axis",
    "denominator_floor",
    "mask_ignored",
    "weighted_unweighted_mix",
    "edge_case_missed",
    "dtype_or_units",
)

DIFFICULTIES = ("base", "hard")


@dataclass(frozen=True)
class Seed:
    id: str
    target: str
    bug_class: str
    origin: str
    source: str
    summary: str
    notes: str
    spec: str
    shown: str
    correct_a: str
    correct_b: str
    reference_test: str
    decoys: tuple[tuple[str, str], ...] = ()
    difficulty: str = "base"

    @property
    def hidden_correct(self) -> tuple[str, ...]:
        return (self.correct_a, self.correct_b)


def _seed_root():
    return files("metric_bug_env").joinpath("seeds")


@cache
def load_seeds() -> tuple[Seed, ...]:
    seeds = []
    for entry in sorted(_seed_root().iterdir(), key=lambda p: p.name):
        if not entry.is_dir() or not entry.joinpath("meta.toml").is_file():
            continue
        meta = tomllib.loads(entry.joinpath("meta.toml").read_text())
        if meta["id"] != entry.name:
            raise ValueError(f"seed dir {entry.name} has id {meta['id']}")
        if meta["bug_class"] not in BUG_CLASSES:
            raise ValueError(f"seed {entry.name}: unknown bug class {meta['bug_class']}")
        if meta.get("difficulty", "base") not in DIFFICULTIES:
            raise ValueError(f"seed {entry.name}: unknown difficulty {meta['difficulty']}")

        def read(name: str) -> str:
            return entry.joinpath(name).read_text()

        seeds.append(
            Seed(
                id=meta["id"],
                target=meta["target"],
                bug_class=meta["bug_class"],
                origin=meta["origin"],
                source=meta["source"],
                summary=meta["summary"],
                notes=meta.get("notes", ""),
                spec=read("spec.md"),
                shown=read("shown.py"),
                correct_a=read("correct_a.py"),
                correct_b=read("correct_b.py"),
                reference_test=read("reference_test.py"),
                decoys=tuple(
                    (name, read(f"decoy_{name}.py"))
                    for name in ("toward", "away")
                    if entry.joinpath(f"decoy_{name}.py").is_file()
                ),
                difficulty=meta.get("difficulty", "base"),
            )
        )
    return tuple(seeds)


def get_seed(seed_id: str) -> Seed:
    for seed in load_seeds():
        if seed.id == seed_id:
            return seed
    raise KeyError(seed_id)
