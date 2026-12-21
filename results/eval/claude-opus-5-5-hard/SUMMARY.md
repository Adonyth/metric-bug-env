# Evaluation: `claude-opus-5-5`

Run directory: `results/eval/claude-opus-5-5-hard`: 24 graded rollouts over 8 tasks. Reward is binary: 1 when the test fails on every hidden buggy run and passes on every hidden correct run.

Hard seeds only, 3 attempts each, 2026-12-21. The replies came from the provider's batch API, with the environment's own messages and at most 4096 output tokens; `scripts/grade_replies.py` graded them.

- Mean reward: **0.958** (23/24 rollouts scored 1)
- Reward histogram: 0: 1, 1: 23
- Zero-weight components (mean over rollouts): `catches_bug` 0.96, `fails_buggy` 1.00, `fails_decoys` 0.96, `has_test` 1.00, `passes_correct` 0.96, `screen_ok` 1.00

## Why rollouts scored 0

| reason | rollouts |
|---|---|
| fails_on_correct | 1 |

## By bug class

| bug class | rollouts | mean reward |
|---|---|---|
| dtype_or_units | 9 | 1.00 |
| edge_case_missed | 15 | 0.93 |

## By seed

| seed | rewards | mean |
|---|---|---|
| `area_mean_polar_rows` | 1 1 1 | 1.00 |
| `direction_error_many_turns` | 1 0 1 | 0.67 |
| `ece_top_bin` | 1 1 1 | 1.00 |
| `gaussian_nll_partial_floor` | 1 1 1 | 1.00 |
| `psnr_integer_overflow` | 1 1 1 | 1.00 |
| `rmse_half_precision` | 1 1 1 | 1.00 |
| `spectrum_odd_grid` | 1 1 1 | 1.00 |
| `valid_time_mixed_batch` | 1 1 1 | 1.00 |
