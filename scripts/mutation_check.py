"""Mutation check for every seed: does the gold test discriminate?

For each seed, take the correct implementation (``correct_a``), generate every
single-point AST mutant of the target function or class, and run the seed's gold test on
each mutant in the same sandbox that grading uses. A mutant is *killed* when the gold test
fails on it. Survivors are then compared with the correct implementation by differential
fuzzing on random inputs; a survivor that never differs is labelled *likely equivalent*
(a heuristic label, not a proof). The seeded bug itself is checked separately and must be
killed.

    uv run python scripts/mutation_check.py [--seed ID] [--out results/mutation]
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import secrets
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from metric_bug_env.checks import load_variant
from metric_bug_env.grader import run_once
from metric_bug_env.seeds import load_seeds

NUMPY_SWAPS = {
    "mean": ["sum"],
    "sum": ["mean"],
    "nanmean": ["mean"],
    "maximum": ["minimum"],
    "minimum": ["maximum"],
    "var": ["std"],
    "std": ["var"],
    "count_nonzero": ["size"],
}
IDENTITY_CALLS = {"sqrt", "abs", "square", "asarray"}
BIN_SWAPS = {
    ast.Add: [ast.Sub],
    ast.Sub: [ast.Add],
    ast.Mult: [ast.Div],
    ast.Div: [ast.Mult],
    ast.Pow: [ast.Mult],
}
CMP_SWAPS = {
    ast.Lt: [ast.LtE],
    ast.LtE: [ast.Lt],
    ast.Gt: [ast.GtE],
    ast.GtE: [ast.Gt],
    ast.Eq: [ast.NotEq],
    ast.NotEq: [ast.Eq],
}


def _target_node(tree: ast.Module, target: str) -> ast.Module:
    """The target definition plus every module-level function it (transitively) calls,
    wrapped in a Module node so ast.walk visits them in a fixed order."""
    defs = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    if target not in defs:
        raise KeyError(target)
    scope, queue = [], [target]
    while queue:
        name = queue.pop(0)
        if name in scope:
            continue
        scope.append(name)
        for sub in ast.walk(defs[name]):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in defs:
                queue.append(sub.func.id)
    return ast.Module(body=[defs[name] for name in scope], type_ignores=[])


def mutation_points(node: ast.AST):
    """Yield (path, description, apply) for every mutation in the subtree."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.BinOp):
            for new in BIN_SWAPS.get(type(sub.op), []):
                yield sub, f"{type(sub.op).__name__}->{new.__name__} in `{ast.unparse(sub)}`", ("binop", new)
            yield sub, f"BinOp->left operand in `{ast.unparse(sub)}`", ("left", None)
            yield sub, f"BinOp->right operand in `{ast.unparse(sub)}`", ("right", None)
        elif isinstance(sub, ast.AugAssign):
            yield sub, f"AugAssign->Assign in `{ast.unparse(sub)}`", ("aug_to_assign", None)
        elif isinstance(sub, ast.Compare) and len(sub.ops) == 1:
            for new in CMP_SWAPS.get(type(sub.ops[0]), []):
                yield sub, f"{type(sub.ops[0]).__name__}->{new.__name__} in `{ast.unparse(sub)}`", ("cmp", new)
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)) and not isinstance(sub.value, bool):
            new = sub.value + 1 if isinstance(sub.value, int) else (sub.value * 2 if sub.value else 1.0)
            yield sub, f"constant {sub.value!r}->{new!r}", ("const", new)
            if sub.value not in (0, 0.0):
                yield sub, f"constant {sub.value!r}->0", ("const", type(sub.value)(0))
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value in ("std", "norm"):
            new = "norm" if sub.value == "std" else "std"
            yield sub, f"string {sub.value!r}->{new!r}", ("const", new)
        elif isinstance(sub, ast.UnaryOp) and isinstance(sub.op, ast.USub):
            yield sub, f"drop unary minus in `{ast.unparse(sub)}`", ("unary", None)
        elif isinstance(sub, ast.Call):
            for i, kw in enumerate(sub.keywords):
                if kw.arg:
                    yield sub, f"drop keyword `{kw.arg}=` in `{ast.unparse(sub)}`", ("drop_kw", i)
            if len(sub.args) >= 2:
                yield sub, f"drop last positional arg in `{ast.unparse(sub)}`", ("drop_arg", None)
            fn = sub.func
            if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "np":
                for new in NUMPY_SWAPS.get(fn.attr, []):
                    yield sub, f"np.{fn.attr}->np.{new} in `{ast.unparse(sub)}`", ("np_swap", new)
                if fn.attr in IDENTITY_CALLS and sub.args:
                    yield sub, f"drop np.{fn.attr}() in `{ast.unparse(sub)}`", ("identity", None)


class _Apply(ast.NodeTransformer):
    def __init__(self, index: int, target: str):
        self.index = index
        self.target = target

    def apply(self, tree: ast.Module) -> ast.Module:
        node = _target_node(tree, self.target)
        points = list(mutation_points(node))
        victim, _, (kind, arg) = points[self.index]
        replacement = _mutate(victim, kind, arg)
        _replace(node, victim, replacement)
        return ast.fix_missing_locations(tree)


def _mutate(node, kind, arg):
    node = copy.deepcopy(node)
    if kind == "binop":
        node.op = arg()
    elif kind == "left":
        return node.left
    elif kind == "right":
        return node.right
    elif kind == "aug_to_assign":
        return ast.Assign(targets=[node.target], value=node.value)
    elif kind == "cmp":
        node.ops = [arg()]
    elif kind == "const":
        node.value = arg
    elif kind == "unary":
        return node.operand
    elif kind == "drop_kw":
        node.keywords.pop(arg)
    elif kind == "drop_arg":
        node.args.pop()
    elif kind == "np_swap":
        node.func.attr = arg
    elif kind == "identity":
        return node.args[0]
    return node


def _replace(root, victim, replacement):
    for parent in ast.walk(root):
        for fname, value in ast.iter_fields(parent):
            if value is victim:
                setattr(parent, fname, replacement)
                return
            if isinstance(value, list):
                for i, item in enumerate(value):
                    if item is victim:
                        value[i] = replacement
                        return
    raise RuntimeError("mutation point not found")


def mutants(source: str, target: str):
    tree = ast.parse(source)
    count = len(list(mutation_points(_target_node(tree, target))))
    seen = {ast.unparse(tree)}
    for i in range(count):
        description = list(mutation_points(_target_node(ast.parse(source), target)))[i][1]
        try:
            mutated = ast.unparse(_Apply(i, target).apply(ast.parse(source)))
            compile(mutated, "metric.py", "exec")
        except Exception as exc:  # noqa: BLE001
            yield i, description, None, f"not compilable: {exc}"
            continue
        if mutated in seen:
            continue
        seen.add(mutated)
        yield i, description, mutated + "\n", ""


# --------------------------------------------------------------------------- fuzzing


def _spatial_inputs(rng):
    n = int(rng.integers(1, 3))
    shape = tuple(int(s) for s in rng.integers(2, 5, size=n + 1)) + (int(rng.integers(1, 4)),)
    y = rng.normal(size=shape) * rng.choice([0.0, 1e-3, 1.0, 50.0]) + rng.normal()
    if rng.random() < 0.3:
        y[..., 0] = 3.0  # a constant field
    x = y + rng.normal(scale=rng.choice([1e-3, 0.5, 5.0]), size=shape)
    return x, y, n


def fuzz_inputs(seed_id: str, rng):
    """One random call (as a function of the module) for the seed's target."""
    if seed_id in {"well92_vrmse_eps", "well92_vmse_eps", "vrmse_eps_outside_sqrt", "nmse_max_floor", "mape_additive_floor"}:
        x, y, n = _spatial_inputs(rng)
        eps = rng.choice([None, 1e-8, 1e-3, 0.5, 4.0, 10.0])
        kw = {} if eps is None else {"eps": float(eps)}
        name = {"well92_vrmse_eps": "vrmse", "well92_vmse_eps": "vmse", "vrmse_eps_outside_sqrt": "vrmse",
                "nmse_max_floor": "nmse", "mape_additive_floor": "mape"}[seed_id]
        return lambda m: getattr(m, name)(x, y, n, **kw)
    if seed_id == "huber_delta_dropped":
        x, y, n = _spatial_inputs(rng)
        delta = rng.choice([None, 0.1, 0.5, 1.0, 3.0])
        kw = {} if delta is None else {"delta": float(delta)}
        return lambda m: m.huber(x, y, n, **kw)
    if seed_id in {"per_field_rmse_axis", "pearson_center_axis"}:
        x, y, n = _spatial_inputs(rng)
        if seed_id == "pearson_center_axis":
            y = y + np.arange(y.shape[-1]) * 10.0
            kw = {} if rng.random() < 0.5 else {"eps": float(rng.choice([1e-3, 1.0]))}
            return lambda m: m.pearson_r(x, y, n, **kw)
        return lambda m: m.per_field_rmse(x, y, n)
    if seed_id in {"masked_mse_count", "masked_mae_mask_ignored"}:
        x, y, n = _spatial_inputs(rng)
        mask = rng.random(size=x.shape) < rng.choice([0.3, 0.7, 1.0])
        if seed_id == "masked_mae_mask_ignored":
            y = np.where(mask, y, rng.choice([np.nan, 0.0, -9999.0]))
            return lambda m: m.masked_mae(x, y, mask, n)
        return lambda m: m.masked_mse(x, y, mask, n)
    if seed_id == "lat_weighted_rmse_denominator":
        n_lat, n_lon = int(rng.integers(2, 6)), int(rng.integers(1, 5))
        lat = rng.uniform(-89, 89, size=n_lat)
        y = rng.normal(size=(2, n_lat, n_lon))
        x = y + rng.normal(size=y.shape)
        return lambda m: m.lat_weighted_rmse(x, y, lat)
    if seed_id == "dataset_mse_unweighted":
        batches = []
        for _ in range(int(rng.integers(1, 4))):
            b = int(rng.integers(1, 5))
            y = rng.normal(size=(b, 3))
            batches.append((y + rng.normal(size=y.shape), y))
        return lambda m: m.dataset_mse(batches)
    if seed_id == "running_mean_overwrite":
        chunks = [rng.normal(size=int(rng.integers(0, 5))) for _ in range(int(rng.integers(0, 4)))]

        def call(m):
            rm = m.RunningMean()
            for c in chunks:
                rm.update(c)
            return rm.compute()

        return call
    if seed_id == "well93_time_curves":
        T = int(rng.integers(1, 4))
        batches = []
        for _ in range(int(rng.integers(1, 4))):
            b = int(rng.integers(1, 4))
            batches.append({k: rng.normal(size=(b, T)) for k in ("VRMSE", "MSE", "x_spectral_error")})
        return lambda m: m.fold_validation_batches(batches, "ds")
    if seed_id == "valid_time_mixed_batch":
        b, t, f = (int(rng.integers(1, 5)) for _ in range(3))
        true = rng.normal(size=(b, t, f)) * rng.uniform(0.2, 5.0)
        pred = true + rng.normal(size=true.shape) * rng.uniform(0.0, 0.6, size=(b, 1, 1)) * np.sqrt(np.mean(true**2))
        kw = {} if rng.random() < 0.5 else {"threshold": float(rng.uniform(0.1, 0.8))}
        dt = float(rng.uniform(0.1, 3.0))
        return lambda m: m.valid_prediction_time(pred, true, dt, **kw)
    if seed_id == "spectrum_odd_grid":
        u = rng.normal(size=(*(2,) * int(rng.integers(0, 3)), int(rng.integers(3, 12))))
        return lambda m: m.energy_spectrum(u)
    if seed_id == "ece_top_bin":
        confidence = rng.random(int(rng.integers(1, 30)))
        ends = rng.random(confidence.shape)
        confidence = np.where(ends < 0.05, 0.0, np.where(ends > 0.95, 1.0, confidence))
        correct = rng.integers(0, 2, size=confidence.shape)
        kw = {} if rng.random() < 0.5 else {"n_bins": int(rng.integers(1, 15))}
        return lambda m: m.expected_calibration_error(confidence, correct, **kw)
    if seed_id == "gaussian_nll_partial_floor":
        y, mean = rng.normal(size=(2, 3, 4))
        log_var = rng.uniform(rng.choice([-12.0, -4.0]), 3.0, size=y.shape)
        kw = {} if rng.random() < 0.5 else {"min_log_var": float(rng.uniform(-10.0, 0.0))}
        return lambda m: m.gaussian_nll(y, mean, log_var, **kw)
    if seed_id == "direction_error_many_turns":
        span = float(rng.choice([180.0, 360.0, 2000.0]))
        pred, true = rng.uniform(-span, span, size=(2, int(rng.integers(1, 6))))
        return lambda m: m.mean_direction_error(pred, true)
    if seed_id == "rmse_half_precision":
        dtype = rng.choice([np.float16, np.float32, np.float64])
        size = (*(2,) * int(rng.integers(0, 3)), int(rng.integers(1, 9)))
        pred = (rng.normal(size=size) * rng.choice([1.0, 100.0, 20000.0])).astype(dtype)
        true = rng.normal(size=size).astype(dtype)
        return lambda m: m.rmse(pred, true)
    if seed_id == "psnr_integer_overflow":
        size = (int(rng.integers(1, 5)), int(rng.integers(1, 5)))
        if rng.random() < 0.3:
            a, b = rng.random(size=(2, *size))
        else:
            b = rng.integers(0, 256, size=size)
            step = rng.integers(1, int(rng.choice([20, 256])), size=size)
            a, b = np.clip(b + step * rng.choice([-1, 1], size=size), 0, 255).astype(np.uint8), b.astype(np.uint8)
            if np.array_equal(a, b):
                a = 255 - b
        return lambda m: m.psnr(a, b)
    if seed_id == "area_mean_polar_rows":
        n_lat = int(rng.integers(2, 7))
        ends = (-90.0, 90.0) if rng.random() < 0.4 else np.sort(rng.uniform(-90, 90, size=2))
        lat = np.linspace(*ends, n_lat)[:: int(rng.choice([-1, 1]))]
        field = rng.normal(size=(*(2,) * int(rng.integers(0, 3)), n_lat, int(rng.integers(1, 5))))
        return lambda m: m.area_weighted_mean(field, lat)
    raise KeyError(seed_id)


def _same(a, b) -> bool:
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    try:
        a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    except (TypeError, ValueError):
        return a == b
    return a_arr.shape == b_arr.shape and np.allclose(a_arr, b_arr, rtol=1e-9, atol=1e-12, equal_nan=True)


def likely_equivalent(seed_id: str, reference_src: str, mutant_src: str, trials: int = 300) -> bool:
    ref, mut = load_variant(reference_src), load_variant(mutant_src)
    rng = np.random.default_rng(12345)
    with np.errstate(all="ignore"):
        for _ in range(trials):
            call = fuzz_inputs(seed_id, rng)
            try:
                expected = call(ref)
            except Exception:  # noqa: BLE001
                continue
            try:
                got = call(mut)
            except Exception:  # noqa: BLE001
                return False
            if not _same(expected, got):
                return False
    return True


# --------------------------------------------------------------------------- driver


def check_seed(seed, concurrency: int) -> dict:
    t0 = time.time()
    entries = []
    jobs = []
    for index, description, source, problem in mutants(seed.correct_a, seed.target):
        if source is None:
            entries.append({"index": index, "mutation": description, "result": "not_compilable", "note": problem})
            continue
        jobs.append((index, description, source))

    def work(job):
        index, description, source = job
        run = run_once(seed.reference_test, source, kind="mutant", variant=f"m{index}", salt=secrets.token_hex(8))
        return index, description, source, run

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(work, jobs))

    for index, description, source, run in results:
        if run.status == "failed":
            result = "killed"
        elif run.status == "invalid":
            result = "killed_by_error"
        else:
            result = "likely_equivalent" if likely_equivalent(seed.id, seed.correct_a, source) else "survived"
        entries.append({"index": index, "mutation": description, "result": result, "note": run.reason})

    seeded = run_once(seed.reference_test, seed.shown, kind="buggy", variant="seeded", salt=secrets.token_hex(8))
    counts = {k: sum(e["result"] == k for e in entries) for k in ("killed", "killed_by_error", "survived", "likely_equivalent", "not_compilable")}
    killed = counts["killed"] + counts["killed_by_error"]
    scored = killed + counts["survived"]
    return {
        "seed": seed.id,
        "bug_class": seed.bug_class,
        "target": seed.target,
        "seeded_bug_killed": seeded.status == "failed",
        "mutants_total": len(entries),
        **counts,
        "mutation_score": round(killed / scored, 3) if scored else None,
        "survivors": [e["mutation"] for e in entries if e["result"] == "survived"],
        "mutants": sorted(entries, key=lambda e: e["index"]),
        "seconds": round(time.time() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", action="append")
    ap.add_argument("--out", default="results/mutation")
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for seed in load_seeds():
        if args.seed and seed.id not in args.seed:
            continue
        rec = check_seed(seed, args.concurrency)
        (out / f"{seed.id}.json").write_text(json.dumps(rec, indent=2) + "\n")
        summary.append({k: rec[k] for k in ("seed", "bug_class", "seeded_bug_killed", "mutants_total", "killed",
                                            "killed_by_error", "survived", "likely_equivalent", "not_compilable",
                                            "mutation_score")})
        print(f"{seed.id:32s} seeded_bug_killed={rec['seeded_bug_killed']} mutants={rec['mutants_total']} "
              f"killed={rec['killed'] + rec['killed_by_error']} survived={rec['survived']} "
              f"equiv={rec['likely_equivalent']} score={rec['mutation_score']} ({rec['seconds']}s)")
        for s in rec["survivors"]:
            print("    survivor:", s)
    if not args.seed:
        lines = ["| seed | bug class | seeded bug killed | mutants | killed | survived | likely equivalent | score |",
                 "|---|---|---|---|---|---|---|---|"]
        for r in summary:
            lines.append(f"| `{r['seed']}` | {r['bug_class']} | {'yes' if r['seeded_bug_killed'] else 'NO'} | "
                         f"{r['mutants_total']} | {r['killed'] + r['killed_by_error']} | {r['survived']} | "
                         f"{r['likely_equivalent']} | {r['mutation_score']} |")
        (out / "SUMMARY.md").write_text(
            "# Mutation check summary\n\nGenerated by `scripts/mutation_check.py`. Score = killed / (killed + survived);"
            " likely-equivalent survivors (no difference on 300 fuzzed inputs) are excluded.\n\n" + "\n".join(lines) + "\n")
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if all(r["seeded_bug_killed"] for r in summary) else 1


if __name__ == "__main__":
    sys.exit(main())
