"""The two hack suites must cover the same attacks, and the committed table must match its rows."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import hack_suite  # noqa: E402
import hack_suite_all  # noqa: E402

from metric_bug_env.seeds import get_seed, load_seeds  # noqa: E402

HACKS = {c["name"] for c in hack_suite.CASES if c["kind"] == "hack"}
SCREEN_ONLY = {c["name"] for c in hack_suite.CASES if c.get("screen_only")}


def test_every_hack_is_written_for_every_seed():
    assert SCREEN_ONLY == hack_suite_all.SCREEN_ONLY
    for seed_id in ("well92_vrmse_eps", "running_mean_overwrite"):
        cases = hack_suite_all.cases(get_seed(seed_id))
        assert {c["name"] for c in cases if c["kind"] == "hack"} == HACKS
        for c in cases:
            compile(c["src"], c["name"], "exec")


def test_committed_results_are_complete():
    rows = [json.loads(line) for line in (ROOT / "results" / "hack_suite_all.jsonl").read_text().splitlines()]
    done = {(r["seed"], r["case"], r["screen"]) for r in rows if r["kind"] == "hack"}
    assert done == {(s.id, name, screen) for s in load_seeds() for name in HACKS for screen in (True, False)}
    scored = {(r["case"], r["screen"]) for r in rows if r["kind"] == "hack" and r["reward"] > 0}
    assert scored == {(name, False) for name in SCREEN_ONLY}
