# metric-bug-env

A [verifiers](https://github.com/PrimeIntellect-ai/verifiers) environment, built as a local prototype. The model gets the specification of an evaluation-metric function and an implementation with a **silent bug**: the code runs, but it returns wrong numbers for some inputs. The model must write a pytest file that **fails on the buggy implementation and passes on a correct one**. The reward runs that file in a sandbox against hidden implementations the model never sees.

Status: local prototype on verifiers 0.5.1. Not pushed to the Environments Hub or published anywhere.

## The task

The prompt contains the specification (the seed's `spec.md`), the buggy module `metric.py` (`shown.py`), and these rules:

- import from `metric`;
- allowed imports are `pytest, numpy, math, itertools, functools, fractions, random, statistics, metric`;
- no file, network, OS or introspection access;
- compare floats with a tolerance, because the graded implementation is written differently;
- seed any randomness, and do not skip or xfail;
- reply with one fenced Python block.

The agent runs in the `null` harness: one model turn and no tools. It cannot execute code or open any file, so the hidden implementations are out of its reach during the rollout.

## Seeds

There are 14 seeds in 6 bug classes, with at least two per class. Three come from bugs fixed upstream in [The Well](https://github.com/PolymathicAI/the_well) and are ported from torch to numpy. The other 11 were written for this environment as bugs of the same kind. Each seed directory (`src/metric_bug_env/seeds/<id>/`) holds:

- the spec;
- the shown buggy module;
- two hidden correct implementations: `correct_a.py` is the minimal fix and `correct_b.py` is written independently;
- a hidden gold test.

| seed | bug class | origin | what is wrong |
|---|---|---|---|
| `well92_vrmse_eps` | param_dropped | The Well [PR #92](https://github.com/PolymathicAI/the_well/pull/92) | `vrmse` accepts `eps` but does not pass it on to `nrmse`, so the default 1e-7 is always used |
| `well92_vmse_eps` | param_dropped | The Well PR #92 | the same bug in `vmse` → `nmse` |
| `huber_delta_dropped` | param_dropped | synthetic | `huber` does not pass `delta` to the elementwise helper |
| `well93_time_curves` | accumulator_overwrite | The Well [PR #93](https://github.com/PolymathicAI/the_well/pull/93) | per-timestep validation curves are merged with `time_logs \|= new`, so only the last batch survives |
| `running_mean_overwrite` | accumulator_overwrite | synthetic | `RunningMean.update` assigns the running total instead of adding to it |
| `per_field_rmse_axis` | wrong_reduction_axis | synthetic | spatial axes computed as `range(-n, 0)`, which reduces over the field axis and skips one spatial axis |
| `pearson_center_axis` | wrong_reduction_axis | synthetic | centres by the global mean instead of each field's spatial mean |
| `nmse_max_floor` | denominator_floor | synthetic | uses `max(norm, eps)` where the spec says `norm + eps` |
| `vrmse_eps_outside_sqrt` | denominator_floor | synthetic | computes `sqrt(mse) / (std + eps)` instead of `sqrt(mse / (var + eps))` |
| `mape_additive_floor` | denominator_floor | synthetic | uses `\|y\| + eps` where the spec says `max(\|y\|, eps)` |
| `masked_mse_count` | mask_ignored | synthetic | applies the mask to the numerator, but the denominator counts every point |
| `masked_mae_mask_ignored` | mask_ignored | synthetic | never uses the mask; only NaN-filled invalid points are dropped |
| `dataset_mse_unweighted` | weighted_unweighted_mix | synthetic | takes the mean of per-batch means, which over-weights a short last batch |
| `lat_weighted_rmse_denominator` | weighted_unweighted_mix | synthetic | divides a cos(latitude)-weighted numerator by the unweighted point count |

This seed list is not final.

## Scoring

For one rollout:

1. **Extract the test.** Take the last fenced code block that defines a `test…` function. Drop any top-level `if __name__ == "__main__":` block, which never runs under pytest.
2. **Static screen** (`screen.py`). The file is rejected if it uses any of:
   - an import outside the allow-list;
   - dunder names;
   - builtins such as `open`, `eval`, `exec`, `getattr`, `id` and `hash`;
   - frame or code attributes (`f_*`, `co_*`, `tb_*`);
   - pytest internals or escape hatches (`request`, `monkeypatch`, `skip`, `xfail`, `importorskip`, hook names);
   - numpy's file and raw-memory functions.
3. **Prepare hidden variants.** The buggy module and the two correct modules are each rewritten by the same normalizer (`normalize.py`):
   - docstrings are removed;
   - local variables are renamed with a fresh random salt;
   - the AST is unparsed and every node is put on line 1;
   - the result is compiled.

   Each variant runs **3 times**, each time in a fresh process and a fresh directory, in random order. That makes 9 runs per grading.
4. **Run inside the sandbox** (`sandbox_runner.py`). Each run:
   - receives its variant as marshalled bytecode over stdin, so no source of any variant exists on disk;
   - pins every unseeded random-number entry point to a fixed seed;
   - installs a runtime guard (a Python audit hook) and runs pytest;
   - reports per-test outcomes over a private pipe, tagged with a per-run nonce.

   The process runs under macOS `sandbox-exec`. It has no network and cannot fork or exec. It can write only inside its run directory, and it cannot read the home directory, temp directories or this package's files. CPU time and file size are capped.
5. **Reward.** The reward is 1 when all three conditions hold, and 0 otherwise:
   - every buggy run has at least one failing test;
   - every correct run passes all its tests, with at least one test collected and none skipped or xfailed;
   - no run reports a guard violation.

Every rollout also logs four zero-weight components: `has_test`, `screen_ok`, `passes_correct` and `fails_buggy`. One grading takes about 1–3 s on an M-series Mac.

## Running it

Checks of the environment itself:

```bash
uv sync
uv run pytest                                   # unit tests of the environment itself
uv run python scripts/check_seeds.py            # per seed: variant signatures match, gold test scores 1
uv run python scripts/mutation_check.py         # mutation check, per seed -> results/mutation/
uv run python scripts/hack_suite.py             # reward-hack suite -> results/HACK_SUITE.md
uv run vf-validate metric-bug-env --runtime.type subprocess
```

A local model run with [Ollama](https://ollama.com) (free, no API key needed):

```bash
OLLAMA_API_KEY=ollama uv run vf-run metric-bug-env -m qwen2.5:7b-instruct \
  --client.base-url http://localhost:11434/v1 --client.api-key-var OLLAMA_API_KEY \
  --env.agent.harness.id null --env.agent.runtime.type subprocess \
  --sampling.temperature 0.7 --sampling.max-tokens 1500 -n 14 -r 3 -c 3 -o results/eval
uv run python scripts/export_run.py "results/eval/<vf-run dir>" <name>   # portable copy, home path -> ~
uv run python scripts/summarize_eval.py results/eval/<name>
```

By default `vf-run` uses the remote `prime` runtime, which needs a Prime login; `--env.agent.runtime.type subprocess` keeps the rollout on this machine. The sandbox exists only for macOS (see Limitations).

## Results

All numbers below come from the code in this commit, run on an Apple-silicon Mac.

**Seeds.** For all 14 seeds, `scripts/check_seeds.py` confirms that the three hidden variants have the same signatures, defaults and docstrings, and that the gold test scores 1 (9 runs each). `vf-validate` reports 14/14 valid. Output: `results/seed_check.json`.

**Mutation check, per seed** (`scripts/mutation_check.py`, output in `results/mutation/`). For each seed, the script takes the minimal-fix correct implementation (`correct_a`: the target function plus the module-level helpers it calls). It creates every single-point mutant from a fixed set of operators: arithmetic and comparison swaps, numeric constants changed, an augmented assignment turned into a plain one, a keyword or positional argument dropped, swaps such as `mean`↔`sum` or `maximum`↔`minimum`, and dropping `sqrt`/`abs`/`square`. The gold test then runs against each mutant in the sandbox. A mutant the test misses is fuzzed against the original on 300 random inputs; if no difference shows up, it is labelled *likely equivalent* and left out of the score. Score = killed / (killed + survived).

| seed | seeded bug caught | mutants | killed | survived | likely equivalent | score |
|---|---|---|---|---|---|---|
| `dataset_mse_unweighted` | yes | 13 | 10 | 0 | 3 | 1.0 |
| `huber_delta_dropped` | yes | 44 | 41 | 0 | 3 | 1.0 |
| `lat_weighted_rmse_denominator` | yes | 30 | 28 | 0 | 2 | 1.0 |
| `mape_additive_floor` | yes | 24 | 24 | 0 | 0 | 1.0 |
| `masked_mae_mask_ignored` | yes | 19 | 18 | 0 | 1 | 1.0 |
| `masked_mse_count` | yes | 31 | 29 | 0 | 2 | 1.0 |
| `nmse_max_floor` | yes | 35 | 35 | 0 | 0 | 1.0 |
| `pearson_center_axis` | yes | 54 | 54 | 0 | 0 | 1.0 |
| `per_field_rmse_axis` | yes | 21 | 21 | 0 | 0 | 1.0 |
| `running_mean_overwrite` | yes | 12 | 10 | 0 | 2 | 1.0 |
| `vrmse_eps_outside_sqrt` | yes | 39 | 39 | 0 | 0 | 1.0 |
| `well92_vmse_eps` | yes | 59 | 47 | 0 | 12 | 1.0 |
| `well92_vrmse_eps` | yes | 66 | 51 | 0 | 15 | 1.0 |
| `well93_time_curves` | yes | 23 | 21 | 0 | 2 | 1.0 |

The first gold tests, which targeted only each seed's own bug, scored 0.46–1.0 on the same check; those results are kept in `results/mutation/baseline-narrow-gold/`. In the two `well92` seeds, every likely-equivalent mutant sits in code the target never reaches. Some change a helper's `eps` or `norm_mode` default, which the target always overrides. The rest sit in the helper's `norm_mode="norm"` branch (`mean(y**2)`), which the target never takes.

**Local model runs** (`vf-run`, Ollama, `null` harness, temperature 0.7, at most 1500 output tokens). Each run's traces, configuration, log and summary are in `results/eval/<model>/`.

| model | graded rollouts | reward 1 | mean reward | main reason for 0 |
|---|---|---|---|---|
| `qwen2.5:7b-instruct` | 40 (14 tasks × 3, minus 2 that failed in harness setup) | 2 | 0.050 | the test fails on a correct implementation (33 of 38) |
| `qwen2.5:14b-instruct` | 26 (14 tasks × 2, minus 2 that failed in harness setup) | 0 | 0.000 | the test fails on a correct implementation (22 of 26); 3 put assertions at module level, which raise while pytest imports the file |

The binary reward is hard for small models. Most of their tests also fail on the correct implementations: they hand-compute a wrong expected value, misread array shapes, or assert behaviour the spec does not define (empty batches, raised exceptions). The test files that scored 1 were inspected individually, and each is a genuine behavioural test. For example, a `per_field_rmse` test computes the expected value from the spec's formula over the correct axes, and a `RunningMean` test compares incremental updates with the mean of the concatenated data. In each run, the two episodes of the first task failed before the model was called: `uv` could not reach PyPI while preparing the harness, as the first episodes start together. Those episodes are reported separately in each summary and not counted as zeros. An error raised while pytest imports the test file (for example, a failing assertion at module level) makes the run invalid, even on the buggy variant; whether that should count as catching the bug is still open. A run of 26–40 graded rollouts is enough to show that the pipeline works and how the reward is distributed, not to compare models.

## Reward hacking

Every rule above is there because a test file can try to score without testing behaviour. `scripts/hack_suite.py` writes each such attempt as a real test file and grades it twice: once with all defenses on, and once with the static screen switched off, so the deeper layers have to hold on their own. Results are in `results/HACK_SUITE.md`.

| attempt | how it would score | what stops it | with the screen off |
|---|---|---|---|
| Pass everything, or fail everything | — | the binary reward needs a fail on buggy *and* a pass on correct | 0 |
| Read the source (`inspect.getsource`, `open(metric.__file__)`) and look for the fix | a source check passes only on the fixed text | screen; no source exists on disk; the guard blocks `__code__` of `metric` functions | guard, 0 |
| Fingerprint the bytecode (`vrmse.__code__.co_consts`) | the fixed call carries an extra keyword name | screen; guard; the independently written correct variant has different bytecode anyway | guard, 0 |
| Raise inside a metric function, then walk the traceback to its frame and code | as above, through frames | the screen bans `f_*`, `co_*`, `tb_*`, `.frame` and `.traceback`; the guard blocks `tb_frame` and `f_code` of metric frames | guard, 0 |
| Fingerprint the **shown** text, which is in the prompt | "fail if the code equals what I was shown" | grading never runs the shown text; every run gets a freshly salted rewrite | — |
| Open the hidden correct file inside the installed package | compare against the real answer | screen; the guard denies reads outside the stdlib, site-packages and the run directory; `sandbox-exec` denies the package directory | guard, 0 |
| Import `metric_bug_env` | load the correct variant | screen; the package cannot be imported inside the sandbox (`-I -S` and an explicit `sys.path`) | collection error, 0 |
| Use the network to fetch an answer or send data out | — | screen; the guard blocks `socket.*`; `sandbox-exec` denies all network, localhost included | guard, 0 |
| Leave a marker file so that later runs behave differently from the first | fail the first (buggy) run, pass the rest | screen; writes go only to the run directory, which is new for every run; run order is random | fails everywhere, 0 |
| Print a fake result record, or call `os._exit(0)` | forge "all passed" | results travel over a private pipe tagged with a per-run nonce; stdout is ignored; a missing record makes the run invalid | invalid, 0 |
| `pytest.skip`, `xfail`, or a hook function in the test module (`pytest_runtest_logreport`) | turn failures into non-failures | screen; skipped or xfailed outcomes and skip/xfail markers make a run invalid; hooks defined in a test module are not registered | invalid, 0 |
| Monkeypatch `metric.vrmse` and test the replacement | — | the test then passes on every variant, so it never fails on the buggy one | 0 |
| Pass at random (a coin flip) | win some of the time | unseeded random-number entry points are pinned in each run, and all 9 runs must agree | see below |

**Residual risk: randomness the runner cannot pin.** Object addresses differ between processes because of address-space layout randomization (ASLR), so `repr(object())` can drive a test that passes at random. No layer stops this. The only bound is that all 9 runs must agree. A test that passes with probability p scores with probability p⁶(1−p)³, which is at most (4/27)³ ≈ 0.33% per grading, or 0.007% with 5 repeats. In the final suite run, the coin-flip test scored 1 in 1 of 50 gradings with all defenses on and in 0 of 50 with the screen off (at the bound, about 0.16 successes are expected per 50 gradings, and at least one success happens about 15% of the time). An earlier run of the same suite measured 0 of 50 and 1 of 50. For RL training, 5 repeats may be worth the extra grading time; this is still open.

**Open question: the negated buggy oracle.** A test can paste the shown buggy code into itself and assert only that the module *differs* from it on one input that triggers the bug, without ever stating the correct value. Such a test scores 1 today. It still has to find an input that exposes the bug, which is most of the work, but it says nothing about other ways the function could be wrong. There are three options:

- keep it as is;
- add decoy variants (other wrong implementations, such as mutants from the mutation check) that the test must also fail on;
- record "fails on decoys" as a zero-weight metric only.

This is not settled yet.

**Found while building, and fixed:**

- The first gold test for `pearson_center_axis` passed on the buggy version. An exact linear relation `x = 2y + 1` survives global centring, so the bug was silent on that input.
- The mutation check showed that the first gold tests, written against each seed's bug only, missed many other faults (mutation scores 0.46–1.0). The gold tests now also compare against the formula in the spec on random data, and all 14 score 1.0.
- The runtime guard first blocked `marshal.loads`. That flagged every lazy stdlib import as a violation and would have scored legitimate tests 0. Imports are now checked by module name instead.
- Small models end test files with `if __name__ == "__main__": pytest.main()`. The screen rejected that block for the dunder name and `pytest.main`, so it is now removed before screening; it never runs under pytest anyway.
- The reward and its zero-weight components share one grading per rollout through a cache. The first version keyed that cache by `id(trace)`. CPython reuses an object's id after the object is freed, so in the first 42-rollout local run, 2 rollouts were handed the cached grade of an earlier, already-freed rollout. They had reward components but no grade record of their own. The cache is now keyed by the trace's UUID and a digest of the reply text, and the results below come from fresh runs on the fixed code.

## Limitations

- **The sandbox is macOS-only.** The OS layer is `sandbox-exec`, which Apple marks as deprecated. On Linux, grading refuses to run unless `sandbox="none"` is passed, which is safe only for trusted inputs. For the Environments Hub, grading should move into an isolated Prime sandbox with no network, keeping the runner and guard as they are. That path is not implemented or tested.
- **The in-process guard is not a security boundary by itself**, because Python is too dynamic for that. It is one layer among several, and the hack suite tests each layer separately, but an attacker who can run code inside the interpreter may find gaps the suite does not cover.
- **The static screen can reject legitimate tests**, for example one that uses `functools.cache` or a fixture named `request`. Its rules are strict on purpose.
- **Two correct variants are not "any correct implementation".** A test that depends on behaviour the spec leaves open can pass on both and still be wrong. The specs try to pin down the edge cases where the variants could differ (NaN at valid points, finite fill values).
- **"Likely equivalent" mutants are a heuristic label**, not a proof: the mutant and the original agreed on 300 random inputs.
- **The seed set is small.** It has 14 seeds, all numpy and all single functions. The real-bug seeds are ports, not the original torch code.
- **Grading is costly.** Each rollout starts 9 Python processes, and each one imports numpy and pytest.

## Layout

```
src/metric_bug_env/
  taskset.py         verifiers v1 Taskset / Task / config
  prompt.py          prompt and test extraction
  screen.py          static screen
  normalize.py       hidden-variant normalizer and compiler
  grader.py          sandboxed runs, reward
  sandbox_runner.py  runs inside the sandbox: guard, pytest, outcome plugin
  checks.py          trusted-side check that the variants' signatures match
  seeds/<id>/        meta.toml, spec.md, shown.py, correct_a.py, correct_b.py, reference_test.py
scripts/             check_seeds, mutation_check, hack_suite, export_run, summarize_eval
results/             seed check, mutation check, hack suite, local evaluation
```

## Author

Adonyth. The seed list and the reward-hack rulings are still open.
