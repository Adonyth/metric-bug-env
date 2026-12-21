# Evaluation: `claude-sonnet-5-5`

Run directory: `results/eval/claude-sonnet-5-5`: 42 graded rollouts over 14 tasks. Reward is binary: 1 when the test fails on every hidden buggy run and passes on every hidden correct run.

Replies come from the provider's batch API, not from vf-run, with the same system and user messages. Adaptive thinking, effort medium, at most 4096 output tokens. Extraction and grading are the environment's own (scripts/grade_replies.py).

- Mean reward: **1.000** (42/42 rollouts scored 1)
- Reward histogram: 1: 42
- Zero-weight components (mean over rollouts): `catches_bug` 1.00, `fails_buggy` 1.00, `fails_decoys` 1.00, `has_test` 1.00, `passes_correct` 1.00, `screen_ok` 1.00

## Why rollouts scored 0

| reason | rollouts |
|---|---|

## By bug class

| bug class | rollouts | mean reward |
|---|---|---|
| accumulator_overwrite | 6 | 1.00 |
| denominator_floor | 9 | 1.00 |
| mask_ignored | 6 | 1.00 |
| param_dropped | 9 | 1.00 |
| weighted_unweighted_mix | 6 | 1.00 |
| wrong_reduction_axis | 6 | 1.00 |

## By seed

| seed | rewards | mean |
|---|---|---|
| `dataset_mse_unweighted` | 1 1 1 | 1.00 |
| `huber_delta_dropped` | 1 1 1 | 1.00 |
| `lat_weighted_rmse_denominator` | 1 1 1 | 1.00 |
| `mape_additive_floor` | 1 1 1 | 1.00 |
| `masked_mae_mask_ignored` | 1 1 1 | 1.00 |
| `masked_mse_count` | 1 1 1 | 1.00 |
| `nmse_max_floor` | 1 1 1 | 1.00 |
| `pearson_center_axis` | 1 1 1 | 1.00 |
| `per_field_rmse_axis` | 1 1 1 | 1.00 |
| `running_mean_overwrite` | 1 1 1 | 1.00 |
| `vrmse_eps_outside_sqrt` | 1 1 1 | 1.00 |
| `well92_vmse_eps` | 1 1 1 | 1.00 |
| `well92_vrmse_eps` | 1 1 1 | 1.00 |
| `well93_time_curves` | 1 1 1 | 1.00 |
