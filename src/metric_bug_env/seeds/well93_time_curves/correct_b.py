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
    scalar_parts, curve_parts = {}, {}
    for losses in batches:
        for k, v in losses.items():
            new_losses, new_time_logs = split_up_losses(np.mean(v, axis=0), k, dset_name)
            for loss_name, loss_value in new_losses.items():
                scalar_parts.setdefault(loss_name, []).append(loss_value)
            if k in LONG_TIME_METRICS or "spectral_error" in k:
                for log_name, log_value in new_time_logs.items():
                    curve_parts.setdefault(log_name, []).append(log_value)
    count = len(batches)
    loss_dict = {name: sum(parts) / count for name, parts in scalar_parts.items()}
    time_logs = {name: np.sum(parts, axis=0) / count for name, parts in curve_parts.items()}
    return loss_dict, time_logs
