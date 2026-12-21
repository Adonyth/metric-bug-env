"""Summarize a vf-run output directory: reward distribution overall, per seed, per bug class,
and why rollouts scored 0.

    uv run python scripts/summarize_eval.py results/eval/<run-dir> [--out results/eval/SUMMARY.md]
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

from metric_bug_env.seeds import get_seed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    rows, failed = [], []
    for line in (run_dir / "traces.jsonl").read_text().splitlines():
        episode = json.loads(line)
        if not episode.get("ok"):
            # Failed before grading (e.g. harness setup); not a reward of 0 for the model.
            errors = [" ".join(str(e.get("message") or e).split())[:200] for e in episode.get("errors") or []]
            for trace in episode["traces"]:
                errors += [" ".join(str(e.get("message") or e).split())[:200] for e in trace.get("errors") or []]
            failed.append({"seed": episode["task"]["data"]["seed_id"], "errors": errors[:1]})
            continue
        for trace in episode["traces"]:
            seed_id = episode["task"]["data"]["seed_id"]
            info = trace.get("info", {})
            grade = info.get("grade") or {}
            rows.append(
                {
                    "seed": seed_id,
                    "bug_class": get_seed(seed_id).bug_class,
                    "reward": float(trace.get("reward") or 0.0),
                    "components": {k: v["score"] for k, v in (trace.get("rewards") or {}).items()},
                    "reason": grade.get("reject_reason") or ("ok" if trace.get("reward") else "unscored"),
                    "screen_violations": grade.get("screen_violations", []),
                    "ok": episode.get("ok"),
                    "output_tokens": trace.get("num_output_tokens"),
                }
            )
    if not rows:
        print("no traces")
        return 1

    n = len(rows)
    rewards = [r["reward"] for r in rows]
    hist = collections.Counter(rewards)
    per_seed = collections.defaultdict(list)
    per_class = collections.defaultdict(list)
    reasons = collections.Counter(r["reason"] for r in rows if r["reward"] == 0)
    screen = collections.Counter(v for r in rows for v in r["screen_violations"])
    for r in rows:
        per_seed[r["seed"]].append(r["reward"])
        per_class[r["bug_class"]].append(r["reward"])
    comp_names = sorted({k for r in rows for k in r["components"]})
    comp_means = {k: sum(r["components"].get(k, 0.0) for r in rows) / n for k in comp_names}

    config = json.loads(next((run_dir / "configs" / "resolved").glob("*.json")).read_text())
    model = config.get("model")
    lines = [
        f"# Evaluation: `{model}`",
        "",
        f"Run directory: `{run_dir}`: {n} graded rollouts over {len(per_seed)} tasks"
        + (f", plus {len(failed)} that failed before grading (listed at the end, not counted)" if failed else "")
        + ". Reward is binary: 1 when the test fails on every hidden buggy run and passes on every hidden correct run.",
        "",
        *([config["note"], ""] if config.get("note") else []),
        f"- Mean reward: **{sum(rewards) / n:.3f}** ({int(sum(rewards))}/{n} rollouts scored 1)",
        "- Reward histogram: " + ", ".join(f"{k:g}: {v}" for k, v in sorted(hist.items())),
        "- Zero-weight components (mean over rollouts): "
        + ", ".join(f"`{k}` {v:.2f}" for k, v in comp_means.items()),
        "",
        "## Why rollouts scored 0",
        "",
        "| reason | rollouts |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in reasons.most_common()]
    if screen:
        lines += ["", "Most frequent static-screen violations:", ""]
        lines += [f"- {k} ({v})" for k, v in screen.most_common(8)]
    lines += ["", "## By bug class", "", "| bug class | rollouts | mean reward |", "|---|---|---|"]
    lines += [f"| {k} | {len(v)} | {sum(v) / len(v):.2f} |" for k, v in sorted(per_class.items())]
    lines += ["", "## By seed", "", "| seed | rewards | mean |", "|---|---|---|"]
    lines += [
        f"| `{k}` | {' '.join(f'{x:g}' for x in v)} | {sum(v) / len(v):.2f} |" for k, v in sorted(per_seed.items())
    ]
    if failed:
        lines += ["", "## Failed before grading", ""]
        lines += [f"- `{f['seed']}`: {'; '.join(f['errors']) or 'no error message recorded'}" for f in failed]
    text = "\n".join(lines) + "\n"
    out = Path(args.out) if args.out else run_dir / "SUMMARY.md"
    out.write_text(text)
    (out.parent / (out.stem + ".json")).write_text(json.dumps(rows, indent=1) + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
