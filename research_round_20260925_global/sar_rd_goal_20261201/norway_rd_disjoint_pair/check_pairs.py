"""Check that equal-count controls and disjoint pulse pairs use the prescribed geometry."""

import numpy as np

from study import pair_power, select_pairs


order = np.asarray([[7, 8, 6, 9, 5, 10, 4, 11, 3, 12, 2, 13, 1, 14, 0, 15],
                    [15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]])
choices = select_pairs(order)
np.testing.assert_array_equal(choices["near"], [[0, 1], [0, 1]])
np.testing.assert_array_equal(choices["disjoint"], [[0, 15], [0, 1]])
np.testing.assert_array_equal(choices["endpoints"], [[14, 15], [1, 0]])

power = np.ones_like(order, dtype=float)
power[0, :2] = (16, 9)
power[1] = 4
scores = pair_power(power, choices)
np.testing.assert_array_equal(scores["hann_near_mean"], [12.5, 4])
np.testing.assert_array_equal(scores["hann_near_geometric"], [12, 4])
np.testing.assert_array_equal(scores["hann_disjoint_mean"], [8.5, 4])
np.testing.assert_array_equal(scores["hann_disjoint_geometric"], [4, 4])
np.testing.assert_array_equal(scores["hann_endpoints_mean"], [1, 4])
np.testing.assert_array_equal(scores["hann_endpoints_geometric"], [1, 4])

