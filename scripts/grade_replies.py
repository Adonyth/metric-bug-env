"""Grade replies that were produced outside ``vf-run`` (for example by a batch API).

The input has one JSON object per line: ``seed``, ``reply`` (the full reply text), and
optionally ``stop_reason``, ``input_tokens`` and ``output_tokens``. The replies must answer the
exact messages of ``metric_bug_env.prompt`` (``SYSTEM_PROMPT`` and ``build_prompt(seed)``).
Extraction and grading are the ones the environment uses. The output directory has the parts
of vf-run's layout that ``summarize_eval.py`` reads.

    uv run python scripts/grade_replies.py <replies.jsonl> <name> --model <id> [--note "..."]
    uv run python scripts/summarize_eval.py results/eval/<name>
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from metric_bug_env.grader import grade
from metric_bug_env.prompt import extract_test
from metric_bug_env.seeds import get_seed


def grade_row(row: dict) -> dict:
    test = extract_test(row["reply"])
    g = grade(get_seed(row["seed"]), test)
    components = {
        "catches_bug": g.reward,
        "has_test": test is not None,
        "screen_ok": g.screen_ok,
        "passes_correct": g.passes_correct,
        "fails_buggy": g.fails_buggy,
        "fails_decoys": g.fails_decoys,
    }
    trace = {
        "reward": g.reward,
        "rewards": {k: {"score": float(v), "weight": float(k == "catches_bug")} for k, v in components.items()},
        "stop_reason": row.get("stop_reason"),
        "num_input_tokens": row.get("input_tokens"),
        "num_output_tokens": row.get("output_tokens"),
        "last_reply": row["reply"],
        "info": {
            "grade": {
                "reward": g.reward,
                "reject_reason": g.reject_reason,
                "screen_violations": g.screen_violations,
                "runtime_violations": g.violations,
                "runs": [
                    {"kind": r.kind, "variant": r.variant, "status": r.status, "reason": r.reason} for r in g.runs
                ],
            },
            "extracted_test": test,
        },
    }
    return {"ok": True, "task": {"data": {"seed_id": row["seed"]}}, "traces": [trace]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("replies")
    ap.add_argument("name")
    ap.add_argument("--model", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--dest", default="results/eval")
    ap.add_argument("--workers", type=int, default=2, help="gradings at once; each runs up to 4 processes")
    args = ap.parse_args()
    rows = [json.loads(line) for line in Path(args.replies).read_text().splitlines()]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        episodes = list(pool.map(grade_row, rows))
    out = Path(args.dest) / args.name
    (out / "configs" / "resolved").mkdir(parents=True, exist_ok=True)
    config = {"model": args.model, "note": args.note}
    (out / "configs" / "resolved" / "run.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "traces.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    grades = [e["traces"][0]["info"]["grade"] for e in episodes]
    timeouts = sum(r["reason"] == "timeout" for g in grades for r in g["runs"])
    print(f"{len(rows)} replies, {sum(g['reward'] for g in grades):g} scored 1, {timeouts} timed-out runs")
    print("stop reasons:", dict(collections.Counter(r.get("stop_reason") for r in rows)))
    print("reasons for 0:", dict(collections.Counter(g["reject_reason"] for g in grades if not g["reward"])))
    return 1 if timeouts else 0


if __name__ == "__main__":
    sys.exit(main())
