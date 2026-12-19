`fold_validation_batches(batches, dset_name)` aggregates validation metrics over batches.

- `batches` is a non-empty list. Each element is a dict mapping a metric name to an array of shape `(batch_size, T)`: one value per sample and per rollout timestep.
- For each batch and each metric `k`, the per-timestep batch mean is `sub_loss = mean(v, axis=0)` (shape `(T,)`), which `split_up_losses(sub_loss, k, dset_name)` turns into
  - a scalar `f"{dset_name}/{k}_T=all"` equal to `mean(sub_loss)`, and
  - a curve `f"{dset_name}/full_{k}_rollout"` equal to `sub_loss`.
- It returns `(loss_dict, time_logs)`:
  - `loss_dict[name]` is the mean over batches of each scalar (sum over batches divided by `len(batches)`).
  - `time_logs[name]` exists only for metrics `k` in `LONG_TIME_METRICS` or whose name contains `"spectral_error"`, and is the mean over batches of the curve (elementwise; sum over batches divided by `len(batches)`), so every batch contributes equally.

The function under test is `fold_validation_batches`.
