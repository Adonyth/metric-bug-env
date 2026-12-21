"""Check the decoys of every seed on random inputs (trusted code, no sandbox).

For each seed, over ``--trials`` random calls of the target:

- *fair*: whenever an assertion ``np.allclose(result, correct, rtol=tol)`` fails on the shown
  bug, it also fails on both decoys, so pinning the correct value is not punished. This must
  hold without exception for generated decoys; hand-written ones may miss up to 0.5%;
- *blocking*: whenever the shown bug is visibly wrong, at least one decoy differs from it, so
  "differs from the shown code" passes on that decoy;
- *quiet*: where the shown implementation is right, the decoys are right too (generated
  decoys only; hand-written ones may also be wrong elsewhere).

It also checks that a decoy looks like the other variants from outside: same names, signatures
and defaults, and results of the same type, dtype and shape as the correct or the shown one.

    uv run python scripts/decoy_check.py [--trials 300] [--json results/decoy_check.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from mutation_check import fuzz_inputs

from metric_bug_env.checks import fingerprint_mismatches, load_variant
from metric_bug_env.decoys import decoys_for
from metric_bug_env.seeds import load_seeds

HANDWRITTEN_UNFAIR_LIMIT = 0.005
TOLERANCES = (1e-9, 1e-6, 1e-3, 1e-2, 0.05, 0.1)


def close(a, b, rtol: float, atol: float = 1e-12) -> bool:
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(close(x, y, rtol, atol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], rtol, atol) for k in a)
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def kind(value):
    if isinstance(value, (tuple, list)):
        return type(value), tuple(kind(v) for v in value)
    if isinstance(value, dict):
        return dict, tuple(sorted((k, kind(v)) for k, v in value.items()))
    return type(value).__name__, str(getattr(value, "dtype", "")), np.shape(value)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--json", default="results/decoy_check.json")
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    rows, ok_all = [], True
    for seed in load_seeds():
        decoys = dict(decoys_for(seed))
        parity = fingerprint_mismatches({"buggy": seed.shown, "correct_a": seed.correct_a, **decoys})
        correct, shown = load_variant(seed.correct_a), load_variant(seed.shown)
        mods = {name: load_variant(src, salt=f"decoy-{name}") for name, src in decoys.items()}
        rng = np.random.default_rng(2026)
        n = dict(calls=0, assertions=0, unfair=0, shown_wrong=0, unblocked=0, noisy=0, wrong_type=0)
        with np.errstate(all="ignore"):
            for _ in range(args.trials):
                call = fuzz_inputs(seed.id, rng)
                good, bad = call(correct), call(shown)
                n["calls"] += 1
                wrong = not close(bad, good, 1e-6)
                n["shown_wrong"] += wrong
                outs = [call(mod) for mod in mods.values()]
                n["unblocked"] += wrong and all(close(out, bad, 1e-9) for out in outs)
                for out in outs:
                    n["wrong_type"] += kind(out) not in (kind(good), kind(bad))
                    for tol in TOLERANCES:
                        if not close(bad, good, tol):
                            n["assertions"] += 1
                            n["unfair"] += close(out, good, tol)
                    if close(bad, good, 1e-12):
                        n["noisy"] += not close(out, good, 1e-9, atol=1e-11)
        generated = not seed.decoys
        limit = 0 if generated else HANDWRITTEN_UNFAIR_LIMIT * n["assertions"]
        ok = not parity and n["shown_wrong"] > 0 and n["unfair"] <= limit and n["unblocked"] == 0 and n["wrong_type"] == 0 and not (generated and n["noisy"])
        ok_all &= ok
        rows.append({"seed": seed.id, "generated": generated, "ok": ok, "parity_problems": parity, **n})
        print(f"{'OK ' if ok else 'BAD'} {seed.id:32s} generated={generated!s:5} " + " ".join(f"{k}={v}" for k, v in n.items()), *parity)
    Path(args.json).write_text(json.dumps({"trials": args.trials, "tolerances": TOLERANCES, "seeds": rows}, indent=2) + "\n")
    print("all decoys OK" if ok_all else "SOME DECOYS FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
