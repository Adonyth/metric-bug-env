# Evaluation: `claude-sonnet-5-5`

Run directory: `results/eval/claude-sonnet-5-5-hard`: 24 graded rollouts over 8 tasks. Reward is binary: 1 when the test fails on every hidden buggy run and passes on every hidden correct run.

Hard seeds only, 3 attempts each, 2026-12-21. The replies came from the provider's batch API, with the environment's own messages and at most 4096 output tokens; `scripts/grade_replies.py` graded them.

- Mean reward: **1.000** (24/24 rollouts scored 1)
- Reward histogram: 1: 24
- Zero-weight components (mean over rollouts): `catches_bug` 1.00, `fails_buggy` 1.00, `fails_decoys` 1.00, `has_test` 1.00, `passes_correct` 1.00, `screen_ok` 1.00

## Why rollouts scored 0

| reason | rollouts |
|---|---|

## By bug class

| bug class | rollouts | mean reward |
|---|---|---|
| dtype_or_units | 9 | 1.00 |
| edge_case_missed | 15 | 1.00 |

## By seed

| seed | rewards | mean |
|---|---|---|
| `area_mean_polar_rows` | 1 1 1 | 1.00 |
| `direction_error_many_turns` | 1 1 1 | 1.00 |
| `ece_top_bin` | 1 1 1 | 1.00 |
| `gaussian_nll_partial_floor` | 1 1 1 | 1.00 |
| `psnr_integer_overflow` | 1 1 1 | 1.00 |
| `rmse_half_precision` | 1 1 1 | 1.00 |
| `spectrum_odd_grid` | 1 1 1 | 1.00 |
| `valid_time_mixed_batch` | 1 1 1 | 1.00 |
