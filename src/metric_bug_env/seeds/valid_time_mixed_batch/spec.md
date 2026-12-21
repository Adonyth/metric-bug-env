`valid_prediction_time(pred, true, dt, threshold=0.4)` measures how long each forecast in a batch stays accurate. `pred` and `true` have shape `(batch, time, fields)`; the output at index `i` is the state at time `(i + 1) * dt`.

The error of a forecast at one output time is its root mean square error over the fields, divided by the root mean square of that sample's true trajectory (over all of its times and fields). A forecast is valid until its error first exceeds `threshold`: its valid prediction time is the time of the last output before that happens, 0 if the very first output already exceeds the threshold, and the time of the final output if the threshold is never exceeded. The function returns one time per sample, as an array of shape `(batch,)`.

The function under test is `valid_prediction_time`.
