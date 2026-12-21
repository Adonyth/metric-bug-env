`rmse(pred, true)` returns the root mean square error between two arrays of shape `(..., points)` over the last axis, with shape `(...)`.

The arrays may have any floating-point dtype, including half precision (`float16`), as produced by models that run in reduced precision. The stored values are taken as exact: whatever the input dtype, the result is the error between those values with the accuracy of double-precision arithmetic.

The function under test is `rmse`.
