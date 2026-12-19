"""Copy a vf-run output directory into results/eval/<name>/ for committing.

The copy gets a portable directory name (vf-run's contain ':'), and the home directory
in absolute paths (tracebacks, runtime directories) is replaced by '~'. The original
run directory is left untouched.

    uv run python scripts/export_run.py <vf-run dir> <name> [--log <vf-run log>]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

HOME = str(Path.home())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("name")
    ap.add_argument("--log", default=None)
    ap.add_argument("--dest", default="results/eval")
    args = ap.parse_args()
    src = Path(args.run_dir)
    dst = Path(args.dest) / args.name
    if dst.exists():
        shutil.rmtree(dst)
    files = [p for p in src.rglob("*") if p.is_file()]
    if args.log:
        files.append(Path(args.log))
    for path in files:
        rel = path.relative_to(src) if path.is_relative_to(src) else Path("vf-run.log")
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        text = path.read_text(encoding="utf-8", errors="surrogateescape")
        out.write_text(text.replace(HOME, "~"), encoding="utf-8", errors="surrogateescape")
    print(f"exported {len(files)} files to {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
