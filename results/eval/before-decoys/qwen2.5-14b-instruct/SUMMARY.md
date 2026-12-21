# Local evaluation: `qwen2.5:14b-instruct`

Run directory: `results/eval/before-decoys/qwen2.5-14b-instruct`: 26 graded rollouts over 13 tasks, plus 2 that failed before grading (listed at the end, not counted). Reward is binary: 1 when the test fails on every hidden buggy run and passes on every hidden correct run.

- Mean reward: **0.000** (0/26 rollouts scored 1)
- Reward histogram: 0: 26
- Zero-weight components (mean over rollouts): `catches_bug` 0.00, `fails_buggy` 0.85, `has_test` 1.00, `passes_correct` 0.04, `screen_ok` 1.00

## Why rollouts scored 0

| reason | rollouts |
|---|---|
| fails_on_correct | 22 |
| invalid_run | 3 |
| passes_on_buggy | 1 |

## By bug class

| bug class | rollouts | mean reward |
|---|---|---|
| accumulator_overwrite | 4 | 0.00 |
| denominator_floor | 6 | 0.00 |
| mask_ignored | 4 | 0.00 |
| param_dropped | 6 | 0.00 |
| weighted_unweighted_mix | 2 | 0.00 |
| wrong_reduction_axis | 4 | 0.00 |

## By seed

| seed | rewards | mean |
|---|---|---|
| `huber_delta_dropped` | 0 0 | 0.00 |
| `lat_weighted_rmse_denominator` | 0 0 | 0.00 |
| `mape_additive_floor` | 0 0 | 0.00 |
| `masked_mae_mask_ignored` | 0 0 | 0.00 |
| `masked_mse_count` | 0 0 | 0.00 |
| `nmse_max_floor` | 0 0 | 0.00 |
| `pearson_center_axis` | 0 0 | 0.00 |
| `per_field_rmse_axis` | 0 0 | 0.00 |
| `running_mean_overwrite` | 0 0 | 0.00 |
| `vrmse_eps_outside_sqrt` | 0 0 | 0.00 |
| `well92_vmse_eps` | 0 0 | 0.00 |
| `well92_vrmse_eps` | 0 0 | 0.00 |
| `well93_time_curves` | 0 0 | 0.00 |

## Failed before grading

- `dataset_mse_unweighted`: harness setup: RuntimeError: failed to prepare uv script: error: Request failed after 3 retries in 22.3s Caused by: Failed to fetch: `https://pypi.org/simple/httpx/` Caused by: error sending request f
- `dataset_mse_unweighted`: harness setup: RuntimeError: failed to prepare uv script: error: Request failed after 3 retries in 20.5s Caused by: Failed to fetch: `https://pypi.org/simple/httpx2/` Caused by: error sending request 
