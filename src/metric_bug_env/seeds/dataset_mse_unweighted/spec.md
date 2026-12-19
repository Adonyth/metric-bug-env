`dataset_mse(batches)` computes the mean squared error over a whole dataset that arrives in batches.

- `batches` is a non-empty list of `(x, y)` pairs; `x` and `y` in one pair have the same shape `(batch_size, ...)`, and `batch_size` may differ between pairs (for example a shorter final batch).
- The result is a float: the mean of `(x - y)**2` over every element of every batch, so every sample counts equally regardless of which batch it is in.

The function under test is `dataset_mse`.
