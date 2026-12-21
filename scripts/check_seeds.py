"""Check every seed: hidden variants look identical from outside, and the gold test fails
on the buggy variant and both decoys and passes on both correct variants inside the sandbox.

    uv run python scripts/check_seeds.py [--repeats 2] [--json results/seed_check.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from metric_bug_env.checks import fingerprint_mismatches
from metric_bug_env.decoys import decoys_for
from metric_bug_env.grader import grade
from metric_bug_env.seeds import load_seeds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--json", default="results/seed_check.json")
    args = ap.parse_args()

    rows, ok_all = [], True
    for seed in load_seeds():
        t0 = time.time()
        parity = fingerprint_mismatches(
            {"buggy": seed.shown, "correct_a": seed.correct_a, "correct_b": seed.correct_b, **dict(decoys_for(seed))}
        )
        g = grade(seed, seed.reference_test, repeats=args.repeats)
        ok = not parity and g.reward == 1.0
        ok_all &= ok
        rows.append(
            {
                "seed": seed.id,
                "bug_class": seed.bug_class,
                "origin": seed.origin,
                "fingerprint_parity": not parity,
                "parity_problems": parity,
                "gold_reward": g.reward,
                "gold_runs": [(r.kind, r.variant, r.status, r.reason) for r in g.runs],
                "seconds": round(time.time() - t0, 1),
            }
        )
        print(
            f"{'OK ' if ok else 'BAD'} {seed.id:32s} parity={'yes' if not parity else 'NO'} "
            f"gold_reward={g.reward:.0f} runs={len(g.runs)} ({time.time() - t0:.1f}s)"
        )
        for p in parity:
            print("    parity:", p)
        if g.reward != 1.0:
            for r in g.runs:
                print("    run:", r.kind, r.variant, r.status, r.reason, r.violations)
                if r.status == "invalid":
                    print("      ", r.detail.get("output_tail", "")[-800:])
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps({"repeats": args.repeats, "seeds": rows}, indent=2) + "\n")
    print("all seeds OK" if ok_all else "SOME SEEDS FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
