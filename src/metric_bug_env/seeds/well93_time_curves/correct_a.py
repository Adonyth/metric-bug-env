"""Validation aggregation (numpy port of the_well Trainer.validation_loop)."""

import numpy as np

LONG_TIME_METRICS = ("VRMSE", "RMSE", "binned_spectral_mse")


def split_up_losses(sub_loss, metric_name, dset_name):
    """Split one metric's per-timestep values into a scalar and a time curve."""
    scalars = {f"{dset_name}/{metric_name}_T=all": float(np.mean(sub_loss))}
    curves = {f"{dset_name}/full_{metric_name}_rollout": np.asarray(sub_loss, dtype=float)}
    return scalars, curves


def fold_validation_batches(batches, dset_name):
    """Average scalar losses and time curves over validation batches."""
    denom = len(batches)
    loss_dict, time_logs = {}, {}
    for losses in batches:
        for k, v in losses.items():
            sub_loss = np.mean(v, axis=0)
            new_losses, new_time_logs = split_up_losses(sub_loss, k, dset_name)
            if k in LONG_TIME_METRICS or "spectral_error" in k:
                for log_name, log_value in new_time_logs.items():
                    time_logs[log_name] = time_logs.get(log_name, 0.0) + log_value / denom
            for loss_name, loss_value in new_losses.items():
                loss_dict[loss_name] = loss_dict.get(loss_name, 0.0) + loss_value / denom
    return loss_dict, time_logs
