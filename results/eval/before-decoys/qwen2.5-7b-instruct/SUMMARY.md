# Local evaluation: `qwen2.5:7b-instruct`

Run directory: `results/eval/before-decoys/qwen2.5-7b-instruct`: 40 graded rollouts over 14 tasks, plus 2 that failed before grading (listed at the end, not counted). Reward is binary: 1 when the test fails on every hidden buggy run and passes on every hidden correct run.

- Mean reward: **0.050** (2/40 rollouts scored 1)
- Reward histogram: 0: 38, 1: 2
- Zero-weight components (mean over rollouts): `catches_bug` 0.05, `fails_buggy` 0.88, `has_test` 1.00, `passes_correct` 0.12, `screen_ok` 0.95

## Why rollouts scored 0

| reason | rollouts |
|---|---|
| fails_on_correct | 33 |
| passes_on_buggy | 3 |
| screen | 2 |

Most frequent static-screen violations:

- syntax error: closing parenthesis ')' does not match opening parenthesis '[' (line 19) (1)
- import from 'scipy.stats' is not allowed (1)

## By bug class

| bug class | rollouts | mean reward |
|---|---|---|
| accumulator_overwrite | 6 | 0.17 |
| denominator_floor | 9 | 0.00 |
| mask_ignored | 6 | 0.00 |
| param_dropped | 9 | 0.00 |
| weighted_unweighted_mix | 4 | 0.00 |
| wrong_reduction_axis | 6 | 0.17 |

## By seed

| seed | rewards | mean |
|---|---|---|
| `dataset_mse_unweighted` | 0 | 0.00 |
| `huber_delta_dropped` | 0 0 0 | 0.00 |
| `lat_weighted_rmse_denominator` | 0 0 0 | 0.00 |
| `mape_additive_floor` | 0 0 0 | 0.00 |
| `masked_mae_mask_ignored` | 0 0 0 | 0.00 |
| `masked_mse_count` | 0 0 0 | 0.00 |
| `nmse_max_floor` | 0 0 0 | 0.00 |
| `pearson_center_axis` | 0 0 0 | 0.00 |
| `per_field_rmse_axis` | 0 0 1 | 0.33 |
| `running_mean_overwrite` | 0 0 1 | 0.33 |
| `vrmse_eps_outside_sqrt` | 0 0 0 | 0.00 |
| `well92_vmse_eps` | 0 0 0 | 0.00 |
| `well92_vrmse_eps` | 0 0 0 | 0.00 |
| `well93_time_curves` | 0 0 0 | 0.00 |

## Failed before grading

- `dataset_mse_unweighted`: harness setup: RuntimeError: failed to prepare uv script: error: Request failed after 3 retries in 27.0s Caused by: Failed to fetch: `https://pypi.org/simple/tenacity/` Caused by: error sending reques
- `dataset_mse_unweighted`: harness setup: RuntimeError: failed to prepare uv script: error: Request failed after 3 retries in 22.5s Caused by: Failed to fetch: `https://pypi.org/simple/certifi/` Caused by: error sending request
