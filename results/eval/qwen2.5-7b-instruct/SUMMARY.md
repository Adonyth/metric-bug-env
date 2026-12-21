# Local evaluation: `qwen2.5:7b-instruct`

Run directory: `results/eval/qwen2.5-7b-instruct`: 42 graded rollouts over 14 tasks. Reward is binary: 1 when the test fails on every hidden buggy run and passes on every hidden correct run.

- Mean reward: **0.000** (0/42 rollouts scored 1)
- Reward histogram: 0: 42
- Zero-weight components (mean over rollouts): `catches_bug` 0.00, `fails_buggy` 0.79, `fails_decoys` 0.00, `has_test` 1.00, `passes_correct` 0.10, `screen_ok` 0.93

## Why rollouts scored 0

| reason | rollouts |
|---|---|
| fails_on_correct | 34 |
| passes_on_buggy | 4 |
| screen | 3 |
| invalid_run | 1 |

Most frequent static-screen violations:

- syntax error: closing parenthesis ')' does not match opening parenthesis '[' on line 11 (line 12) (1)
- syntax error: closing parenthesis ')' does not match opening parenthesis '[' on line 20 (line 22) (1)
- syntax error: closing parenthesis ')' does not match opening parenthesis '[' (line 32) (1)

## By bug class

| bug class | rollouts | mean reward |
|---|---|---|
| accumulator_overwrite | 6 | 0.00 |
| denominator_floor | 9 | 0.00 |
| mask_ignored | 6 | 0.00 |
| param_dropped | 9 | 0.00 |
| weighted_unweighted_mix | 6 | 0.00 |
| wrong_reduction_axis | 6 | 0.00 |

## By seed

| seed | rewards | mean |
|---|---|---|
| `dataset_mse_unweighted` | 0 0 0 | 0.00 |
| `huber_delta_dropped` | 0 0 0 | 0.00 |
| `lat_weighted_rmse_denominator` | 0 0 0 | 0.00 |
| `mape_additive_floor` | 0 0 0 | 0.00 |
| `masked_mae_mask_ignored` | 0 0 0 | 0.00 |
| `masked_mse_count` | 0 0 0 | 0.00 |
| `nmse_max_floor` | 0 0 0 | 0.00 |
| `pearson_center_axis` | 0 0 0 | 0.00 |
| `per_field_rmse_axis` | 0 0 0 | 0.00 |
| `running_mean_overwrite` | 0 0 0 | 0.00 |
| `vrmse_eps_outside_sqrt` | 0 0 0 | 0.00 |
| `well92_vmse_eps` | 0 0 0 | 0.00 |
| `well92_vrmse_eps` | 0 0 0 | 0.00 |
| `well93_time_curves` | 0 0 0 | 0.00 |
