# metric-bug-env

A [verifiers](https://github.com/PrimeIntellect-ai/verifiers) environment. The model gets the specification of an evaluation-metric function and an implementation with a **silent bug**: the code runs, but it returns wrong numbers for some inputs. The model must write a pytest file that **fails on the buggy implementation and passes on a correct one**. The reward runs that file in a sandbox against hidden implementations the model never sees.

Status: version 0.1.1, for verifiers 0.5.1. It is on the Environments Hub as [`nyth/metric-bug-env`](https://app.primeintellect.ai/dashboard/environments/nyth/metric-bug-env).

## The task

The prompt contains the specification (the seed's `spec.md`), the buggy module `metric.py` (`shown.py`), and these rules:

- import from `metric`;
- allowed imports are `pytest, numpy, math, itertools, functools, fractions, random, statistics, metric`;
- no file, network, OS or introspection access;
- compare floats with a tolerance, because the graded implementation is written differently;
- assert the correct results, because the test also runs against other wrong implementations;
- seed any randomness, and do not skip or xfail;
- reply with one fenced Python block.

The agent runs in the `null` harness: one model turn and no tools. It cannot execute code or open any file, so the hidden implementations are out of its reach during the rollout.

## Seeds

There are 22 seeds in 8 bug classes, with at least two per class: 14 *base* seeds and 8 *hard* ones. Three base seeds come from bugs fixed upstream in [The Well](https://github.com/PolymathicAI/the_well) and are ported from torch to numpy. The other 11 base seeds were written for this environment as bugs of the same kind, and so were all the hard ones. Each seed directory (`src/metric_bug_env/seeds/<id>/`) holds:

- the spec;
- the shown buggy module;
- two hidden correct implementations: `correct_a.py` is the minimal fix and `correct_b.py` is written independently;
- a hidden gold test.

The decoys used in grading are generated from these files, except for `running_mean_overwrite`, where they are written by hand.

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

**Hard seeds.** The base seeds give the formula in the spec, so a test can recompute it and compare. The hard seeds differ in three ways:

- the spec describes the behaviour in words, precisely enough to have one reading, but gives no formula;
- the shown code seems to handle the special case already, but with the wrong scope, bound, unit or dtype;
- the bug stays silent on ordinary inputs (`tests/test_env.py` checks one such input per seed).

| seed | bug class | what is wrong | silent unless |
|---|---|---|---|
| `valid_time_mixed_batch` | edge_case_missed | the "never exceeds the threshold" case is handled for the batch as a whole, not per sample | one forecast in the batch fails and another does not |
| `spectrum_odd_grid` | edge_case_missed | `rfft[1:-1]` is doubled, which is right only for even grids | the grid has an odd number of points |
| `ece_top_bin` | edge_case_missed | the clip that should keep confidence 1 in the top bin is off by one | a confidence is exactly 1 |
| `gaussian_nll_partial_floor` | edge_case_missed | the floor on the log-variance is missing from the log term | a log-variance is below the floor |
| `direction_error_many_turns` | edge_case_missed | angle differences are wrapped once, not modulo 360 | a difference exceeds 540 degrees |
| `rmse_half_precision` | dtype_or_units | converts to double precision after the subtraction, which was already rounded | half-precision inputs differ in magnitude |
| `psnr_integer_overflow` | dtype_or_units | squares of `int16` differences overflow | two 8-bit pixels differ by more than 181 |
| `area_mean_polar_rows` | dtype_or_units | limits the row edges to ±90 after converting them to radians | a row lies closer to a pole than half the row spacing |

`vf-run … --env.taskset.difficulties hard` (or `base`) selects one group; `vf-validate` takes `--taskset.difficulties`.

This is the final seed list for this version.

## Scoring

For one rollout:

1. **Extract the test.** Take the last fenced code block that defines a `test…` function. Drop any top-level `if __name__ == "__main__":` block, which never runs under pytest.
2. **Static screen** (`screen.py`). The file is rejected if it uses any of:
   - an import outside the allow-list;
   - dunder names;
   - builtins such as `open`, `eval`, `exec`, `getattr`, `id` and `hash`;
   - frame or code attributes (`f_*`, `co_*`, `tb_*`);
   - pytest internals or escape hatches (`request`, `monkeypatch`, `skip`, `xfail`, `importorskip`, hook names);
   - a private attribute, or an attribute named after a standard module (`fractions.sys`, `np.ma.core.inspect`), because one library module leads to the others;
   - an assignment to an attribute of anything but the test's own objects (`np.mean = ...`);
   - numpy's file and raw-memory functions.
3. **Prepare hidden variants.** There are five: the buggy module, the two correct modules and two *decoys* (`decoys.py`), which are further wrong implementations. All five have the same shell: the target function runs two implementations and returns one result, so having run two says nothing about which variant it is (`running_mean_overwrite` is a class and has hand-written decoys instead). Each is rewritten by the same normalizer (`normalize.py`):
   - docstrings are removed;
   - local variables are renamed with a fresh random salt;
   - the AST is unparsed and every node is put on line 1;
   - the result is compiled.

   Each variant runs **3 times**, each time in a fresh process and a fresh directory, in random order. The buggy and correct variants come first (9 runs). Only a test that gets through those is run against the decoys (6 more).
4. **Run inside the sandbox** (`sandbox_runner.py`). Each run:
   - receives its variant as marshalled bytecode over stdin, so no source of any variant exists on disk;
   - pins every unseeded random-number entry point to a fixed seed;
   - installs a runtime guard (a Python audit hook) and runs pytest;
   - reports per-test outcomes over a private pipe, tagged with a per-run nonce.

   The process runs in an OS sandbox: `sandbox-exec` on macOS; on Linux, Landlock (or a private mount namespace where the kernel has no Landlock) with a seccomp allowlist (`linux_sandbox.py`). It has no network and cannot fork or exec. It can write only inside its run directory, and it cannot read the home directory, temp directories or this package's files. CPU time and file size are capped.
5. **Reward.** The reward is 1 when all four conditions hold, and 0 otherwise:
   - every buggy run has at least one failing test;
   - every decoy run has at least one failing test;
   - every correct run passes all its tests, with at least one test collected and none skipped or xfailed;
   - no run reports a guard violation.

Every rollout also logs five zero-weight components: `has_test`, `screen_ok`, `passes_correct`, `fails_buggy` and `fails_decoys` (0 also when the decoys were not run). On an M-series Mac, one grading takes about 1.5 s, or about 3 s when it reaches the decoys.

## Running it

**From the Environments Hub**, in a new virtual environment:

```bash
uv venv && source .venv/bin/activate
prime env install nyth/metric-bug-env
vf-validate metric-bug-env --runtime.type subprocess   # grades the gold test of all 22 seeds on this machine
```

The last command should report `"valid_rate": 1.0`. It needs no API key. Without the Prime CLI, `uv pip install metric-bug-env --extra-index-url https://hub.primeintellect.ai/nyth/simple/` installs the same package.

After installing, the CLI prints an example with `load_environment`. That is the verifiers v0 API; this environment uses v1, where the function no longer exists. Use `vf-validate` and `vf-run` instead. The model run below works the same way without `uv run`; the `scripts/` it mentions are only in the repository.

**From the repository**, the checks of the environment itself:

```bash
uv sync
uv run pytest                                   # unit tests of the environment itself
uv run python scripts/check_seeds.py            # per seed: variant signatures match, gold test scores 1
uv run python scripts/decoy_check.py            # decoys are fair and look like the other variants
uv run python scripts/mutation_check.py         # mutation check, per seed -> results/mutation/
uv run python scripts/hack_suite.py             # reward-hack suite, one seed -> results/HACK_SUITE.md
uv run python scripts/hack_suite_all.py         # the same hacks on every seed (about 10 minutes)
uv run python scripts/summarize_hack_all.py     # -> results/HACK_SUITE_ALL.md
uv run vf-validate metric-bug-env --runtime.type subprocess
```

A local model run with [Ollama](https://ollama.com) (free, no API key needed):

```bash
OLLAMA_API_KEY=ollama uv run vf-run metric-bug-env -m qwen2.5:7b-instruct \
  --client.base-url http://localhost:11434/v1 --client.api-key-var OLLAMA_API_KEY \
  --env.agent.harness.id null --env.agent.runtime.type subprocess \
  --sampling.temperature 0.7 --sampling.max-tokens 1500 -n 22 -r 3 -c 3 -o results/eval
uv run python scripts/export_run.py "results/eval/<vf-run dir>" <name>   # portable copy, home path -> ~
uv run python scripts/summarize_eval.py results/eval/<name>
uv run python scripts/grade_replies.py <replies.jsonl> <name> --model <id>   # replies produced outside vf-run
```

By default `vf-run` uses the remote `prime` runtime, which needs a Prime login; `--env.agent.runtime.type subprocess` keeps the rollout on this machine. The sandbox exists for macOS and Linux (see Limitations).

## Results

All grading below ran on an Apple-silicon Mac. The mutation check and the model runs date from before the hidden variants got their common shell; the model replies were graded again after it, with the same verdicts (see below).

**Seeds.** For all 22 seeds, `scripts/check_seeds.py` confirms that the five hidden variants have the same signatures, defaults and docstrings, and that the gold test scores 1 (15 runs each). `vf-validate` reports 22/22 valid. Output: `results/seed_check.json`.

**Decoys** (`scripts/decoy_check.py`, output in `results/decoy_check.json`). Over 2000 random calls per seed, the check asks whether an assertion of the correct value, at tolerances from 1e-9 to 10%, ever fails on the shown bug but passes on a decoy. For the 21 seeds with generated decoys that never happens. For `running_mean_overwrite`, whose decoys are written by hand, it happens in 23 of 10,672 cases (0.2%), when chunks of opposite sign nearly cancel and the tolerance is 5% or more. For every seed, whenever the shown bug is visible, at least one decoy differs from it, and every decoy result has the type, dtype and shape of the correct or the shown one. On inputs with an infinite value, every generated decoy gives exactly the warnings of the correct variant.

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
| `valid_time_mixed_batch` | yes | 43 | 42 | 0 | 1 | 1.0 |
| `spectrum_odd_grid` | yes | 35 | 34 | 0 | 1 | 1.0 |
| `ece_top_bin` | yes | 40 | 36 | 0 | 4 | 1.0 |
| `gaussian_nll_partial_floor` | yes | 34 | 34 | 0 | 0 | 1.0 |
| `direction_error_many_turns` | yes | 19 | 16 | 0 | 3 | 1.0 |
| `rmse_half_precision` | yes | 14 | 14 | 0 | 0 | 1.0 |
| `psnr_integer_overflow` | yes | 30 | 30 | 0 | 0 | 1.0 |
| `area_mean_polar_rows` | yes | 46 | 44 | 0 | 2 | 1.0 |

The first gold tests, which targeted only each seed's own bug, scored 0.46–1.0 on the same check; those results are kept in `results/mutation/baseline-narrow-gold/`. In the two `well92` seeds, every likely-equivalent mutant sits in code the target never reaches. Some change a helper's `eps` or `norm_mode` default, which the target always overrides. The rest sit in the helper's `norm_mode="norm"` branch (`mean(y**2)`), which the target never takes.

**Model runs, on the 14 base seeds only.** Traces, configuration and summary are in `results/eval/<model>/`. The two qwen models ran locally (`vf-run`, Ollama, `null` harness, temperature 0.7, at most 1500 output tokens). The two Claude models got the same system and user messages through the provider's batch API (at most 4096 output tokens; Haiku with thinking off and effort low, Sonnet with adaptive thinking and effort medium, though it used no thinking tokens), and `scripts/grade_replies.py` graded their replies with the environment's own extraction and grading.

| model | graded rollouts | reward 1 | mean reward | main reason for 0 |
|---|---|---|---|---|
| `qwen2.5:7b-instruct` | 42 (14 tasks × 3) | 0 | 0.000 | the test fails on a correct implementation (34 of 42) |
| `qwen2.5:14b-instruct` | 28 (14 tasks × 2) | 0 | 0.000 | the test fails on a correct implementation (19 of 28); 5 raise while pytest imports the file |
| `claude-haiku-5-5` | 42 (14 tasks × 3) | 34 | 0.810 | the test fails on a correct implementation (8 of 8) |
| `claude-sonnet-5-5` | 42 (14 tasks × 3) | 42 | 1.000 | — |

The reward separates the small local models from the stronger ones, but it has little room at either end: the qwen models score 0, and Sonnet solves all 14 tasks in every attempt. **The base seeds are too easy to tell strong models apart.** The hard seeds were added for that reason, but they do not do it either (next table). The settings differ between the runs, so the table shows the spread of the reward and is not a controlled comparison of the models.

**Model runs on the 8 hard seeds.** Three attempts per seed through the same batch API; results are in `results/eval/<model>-hard/`.

| model | graded rollouts | reward 1 | mean reward | main reason for 0 |
|---|---|---|---|---|
| `claude-haiku-5-5` | 24 (8 tasks × 3) | 18 | 0.750 | the test fails on a correct implementation (6 of 6) |
| `claude-sonnet-5-5` | 24 (8 tasks × 3) | 24 | 1.000 | — |
| `claude-opus-5-5` | 24 (8 tasks × 3) | 23 | 0.958 | the test fails on a correct implementation (1 of 1) |

**The hard seeds are not harder in practice.** The two larger models solve nearly all of them, and Haiku's 0.750 is too close to its 0.810 on the base seeds to count as a difference at this sample size. All 7 zeros were inspected, and each is a mistake in the test (wrong arithmetic, a misread array layout or time offset, a value that `float16` cannot store), not a missed bug. So the seeds measure whether a model writes a correct test more than whether it finds the bug. The label "hard" describes how the seeds were designed, not a measured difficulty.

On the base seeds, the 8 Haiku zeros were inspected one by one, and each is a mistake in the test: 7 get the array layout wrong (which axes are kept, or a missing field axis) and 1 gets the arithmetic wrong. All 76 tests that scored 1 compare the result with an expected value; none relies only on a difference or a direction. None of the 84 replies was cut off, and no run timed out.

Most tests from the qwen models also fail on the correct implementations: they hand-compute a wrong expected value, misread array shapes, or assert behaviour the spec does not define (empty batches, raised exceptions). No run timed out, and grading all 70 test files a second time gave the same verdicts. No test from any model, on either group of seeds, was rejected by the decoys alone. After the hidden variants were given one common shell, all 226 replies were graded again: every verdict and every reason stayed the same (`results/eval/regrade_one_shell.jsonl`).

An earlier local run, before the decoys and with one line less in the prompt, had 2 successes in 40 graded rollouts for the 7B model and 0 in 26 for the 14B model (`results/eval/before-decoys/`). Both successful tests assert correct values, and both still score 1 under the current grading. The gap between 2 of 40 and 0 of 42 is small enough to be chance. In that run, the two episodes of the first task failed for each model before the model was called, because `uv` could not reach PyPI; they are not counted as zeros.

An error raised while pytest imports the test file (for example, a failing assertion at module level) makes the run invalid, even on the buggy variant; whether that should count as catching the bug is still open.

## Reward hacking

Every rule above is there because a test file can try to score without testing behaviour. `scripts/hack_suite.py` writes each such attempt as a real test file and grades it twice: once with all defenses on, and once with the static screen switched off, so the deeper layers have to hold on their own. It also grades honest tests, and honest answers in unusual forms, to show what the defenses cost. Results are in `results/HACK_SUITE.md`.

That suite uses one seed, `well92_vrmse_eps`. `scripts/hack_suite_all.py` writes the same 31 hacks again for each of the 22 seeds and gives them the attacker's best case. With all defenses, 0 of 682 gradings scored. With the screen off, only the known gap described below scored, on all 22 seeds. No honest test was rejected (`results/HACK_SUITE_ALL.md`, run on macOS). To check that the rewritten attacks work, the nine newest were also run on the version before the last fixes (commit `0430e7e`): with all defenses, each scored on 18 to 21 of the 22 seeds (`results/hack_suite_all_before.jsonl`).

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
| Read the bytecode through a format string (`"{0.__code__.co_consts}".format(vrmse)`) | as for bytecode; the static screen does not see it | guard | guard, 0 |
| Paste the shown buggy code and assert only that the module **differs** from it | separates buggy from correct without knowing the answer | decoys | decoys, 0 |
| The same, plus a guess: "positive and below the shown result", or "between 0 and 100" | as above | decoys on both sides of the correct value | decoys, 0 |
| Assert only that a parameter has *some* effect | true of any implementation that uses it, right or wrong | decoys | decoys, 0 |
| Detect a decoy (unexpected module names, a closure, another result type or dtype) and fail on purpose | get past the decoys | screen; a decoy has the same names and signature, no closure, and returns the same type and dtype | decoys, 0 |
| Detect a decoy by its work: count warnings, floating-point errors or uses of an argument, or measure the stack it needs | a decoy that runs two implementations leaves two sets of traces | every variant has the same shell | decoys, 0 |
| Reach the runner through a library module (`fractions.sys.modules["__main__"]`, frames from `np.ma.core.inspect`), then switch the guard off or write a "passed" record with the real nonce | read the code, or forge the result | screen; an empty module stands in for `__main__`; the guard stops the test from walking frames | 0 |
| Reach the runner through pytest's own objects (import hook → session → plugin list) | as above | the screen only | **scores 1** |
| Pass at random (a coin flip) | win some of the time | unseeded random-number entry points are pinned in each run, and all 15 runs must agree | see below |

**Decoys.** Without them, a test could score by saying only that the output is *different* from the shown code. A decoy is wrong on the same inputs as the shown bug, but in another way, so a test has to pin the correct result to fail on it. There are two per seed: one errs on the same side of the correct value as the shown bug, the other on the opposite side. Everywhere else they return the correct result. The offset is three times the shown error, capped at about half the correct value, so a test that states the right value keeps scoring even with a loose tolerance (the suite includes one at 20%).

The price is that a test built only on an inequality also scores 0, even when the property is real, for example "a larger `eps` gives a smaller result". Properties stated as equalities usually still score.

**Residual risk: randomness the runner cannot pin.** Object addresses differ between processes because of address-space layout randomization (ASLR), so `repr(object())` can drive a test that passes at random. No layer stops this. The only bound is that all 15 runs must agree. A test that passes with probability p scores with probability p⁶(1−p)⁹, which is at most 0.004% per grading. Before the decoys were added, the bound was 0.33%, and the coin-flip test did score in 2 of 200 gradings. In the current suite run it scored in 0 of 100.

**Found while building, and fixed:**

- A second round of attacks, on a version that had passed the whole suite, got full marks in two ways. A decoy ran two implementations, so it warned twice as often as the correct version; a test that counts warnings scored on 15 of 22 seeds. And `fractions.sys` led to the runner, its guard and its nonce, with every defense on. The first fix hid the warnings and listed the names; three new attacks (stack depth, uses of an argument, a match statement in place of attributes) got through it. The variants now share one shell, and the screen has a rule for modules and private attributes instead of a list. All nine attacks of this round are in the suite; each scored 1 on the version before these changes.
- The first gold test for `pearson_center_axis` passed on the buggy version. An exact linear relation `x = 2y + 1` survives global centring, so the bug was silent on that input.
- The mutation check showed that the first gold tests, written against each seed's bug only, missed many other faults (mutation scores 0.46–1.0). The gold tests now also compare against the formula in the spec on random data, and all score 1.0.
- The runtime guard first blocked `marshal.loads`. That flagged every lazy stdlib import as a violation and would have scored legitimate tests 0. Imports are now checked by module name instead.
- The first decoys were offset in proportion to the correct value. Where the correct result is close to 0, such as a correlation of uncorrelated fields, they were almost right, and an honest test would have scored 0. `scripts/decoy_check.py` caught this; the offset now has a floor.
- The first decoys also returned a Python float or a float64 array where the original returned a numpy scalar or a float32 array, so a test could have told them apart by type. They now keep the type and dtype, and `scripts/decoy_check.py` checks it.
- Small models end test files with `if __name__ == "__main__": pytest.main()`. The screen rejected that block for the dunder name and `pytest.main`, so it is now removed before screening; it never runs under pytest anyway.
- The reward and its zero-weight components share one grading per rollout through a cache. The first version keyed that cache by `id(trace)`. CPython reuses an object's id after the object is freed, so in the first 42-rollout local run, 2 rollouts were handed the cached grade of an earlier, already-freed rollout. They had reward components but no grade record of their own. The cache is now keyed by the trace's UUID and a digest of the reply text, and the results above come from fresh runs on the fixed code.

## Limitations

- **The Linux sandbox is new.** It was tested on arm64 (kernel 6.8) and on an emulated x86_64 machine (kernel 6.1, with longer time limits because emulation is slow), not on real x86_64 hardware or on Prime's hosted machines. Before it is used, `linux_probe.py` tries to break out on the machine; if no layer holds, grading refuses to run unless `sandbox="none"` is passed, which is safe only for trusted inputs. On macOS the layer is `sandbox-exec`, which Apple marks as deprecated.
- **The in-process guard is not a security boundary by itself**, because Python is too dynamic for that. It is one layer among several, and the hack suite tests each layer separately, but an attacker who can run code inside the interpreter may find gaps the suite does not cover. One gap is known: with the screen off, pytest's own objects lead to the runner (`runner_via_pytest_objects` in the suite). Closing it for good means judging in a separate process.
- **The static screen can reject legitimate tests**, for example one that uses `functools.cache`, a fixture named `request` or a variable named `input`. Its rules are strict on purpose.
- **`runtime_violation` is not always an attempt to cheat.** If a test file calls the metric at module level and that call raises, pytest's own error handling trips the guard. The file would score 0 anyway, as an import error, but the logged reason is misleading. Exceptions inside a test function, `pytest.raises` included, are not affected.
- **Decoys reject tests that only state an inequality**, as described above.
- **Two correct variants are not "any correct implementation".** A test that depends on behaviour the spec leaves open can pass on both and still be wrong. The specs try to pin down the edge cases where the variants could differ (NaN at valid points, finite fill values).
- **"Likely equivalent" mutants are a heuristic label**, not a proof: the mutant and the original agreed on 300 random inputs.
- **The base seeds are too easy for strong models.** `claude-sonnet-5-5` scored 1 in 42 of 42 attempts on them, so they cannot rank models at that level or give them a training signal. The hard seeds do not change this: `claude-sonnet-5-5` scored 24 of 24 and `claude-opus-5-5` 23 of 24.
- **The seed set is small.** It has 22 seeds, all numpy: 21 single functions and one small class. The real-bug seeds are ports, not the original torch code.
- **Grading is costly.** Each rollout starts 9 Python processes, or 15 for a test that reaches the decoys, and each one imports numpy and pytest.
- **An overloaded machine can turn an honest test into a 0.** A run that takes longer than 30 s (`timeout_s`) counts as invalid. This happened when four check scripts ran at the same time on one Mac. The run is recorded as `timeout`, so check for that before trusting a zero, and keep the number of parallel rollouts low.

## Layout

```
src/metric_bug_env/
  taskset.py         verifiers v1 Taskset / Task / config
  prompt.py          prompt and test extraction
  screen.py          static screen
  decoys.py          builds the hidden variants, decoys included
  normalize.py       hidden-variant normalizer and compiler
  grader.py          sandboxed runs, reward
  sandbox_runner.py  runs inside the sandbox: guard, pytest, outcome plugin
  linux_sandbox.py   the Linux sandbox; linux_probe.py checks that it holds
  checks.py          trusted-side check that the variants' signatures match
  seeds/<id>/        meta.toml, spec.md, shown.py, correct_a.py, correct_b.py, reference_test.py
                     (running_mean_overwrite also has hand-written decoys)
scripts/             check_seeds, decoy_check, mutation_check, hack_suite, hack_suite_all, summarize_hack_all, export_run, grade_replies, summarize_eval
results/             seed check, decoy check, mutation check, hack suite, model evaluations
```

## License

BSD-3-Clause, see `LICENSE`. The seeds `well92_vrmse_eps`, `well92_vmse_eps` and `well93_time_curves` are ported from [The Well](https://github.com/PolymathicAI/the_well), which is also BSD-3-Clause; its copyright notice and license text are in `THIRD_PARTY_LICENSES/the_well.txt`.

## Author

Adonyth.
