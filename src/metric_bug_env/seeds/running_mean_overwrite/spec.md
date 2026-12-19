`RunningMean` computes the mean of every element passed to it across many calls, without storing the elements.

- `RunningMean()` starts empty.
- `update(values)` takes an array (any shape) and folds all its elements into the running statistics.
- `compute()` returns the arithmetic mean of all elements passed to `update` so far, as a float. With no elements it returns `nan`.

The class under test is `RunningMean`.
