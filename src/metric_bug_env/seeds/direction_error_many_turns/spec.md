`mean_direction_error(pred, true)` compares predicted and true directions, such as wind directions or headings. Both are arrays of the same shape holding angles in degrees. Any real number is a valid angle: headings may be negative or may have accumulated turns, and angles that differ by whole turns are the same direction.

The error of one prediction is the smallest angle between the two directions, so it is never more than 180 degrees. The function returns the mean error over all elements in degrees, as a float.

The function under test is `mean_direction_error`.
