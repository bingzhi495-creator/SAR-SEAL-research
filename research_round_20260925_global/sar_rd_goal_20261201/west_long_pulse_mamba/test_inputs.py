"""Check the length controls on distinguishable pulse pairs."""

import unittest
import numpy as np

from study import long_inputs


class TestApertureControls(unittest.TestCase):
    def setUp(self):
        self.p = np.broadcast_to(np.arange(128)[None, :, None], (6, 128, 6)).copy()
        self.calls = np.column_stack((np.zeros(6), np.arange(6), np.arange(6) + 1))

    def test_same_length_without_new_observations(self):
        short = long_inputs("short64", self.p, self.calls)
        repeated = long_inputs("repeat64", self.p, self.calls)
        np.testing.assert_array_equal(short, self.p[:, 48:80])
        np.testing.assert_array_equal(repeated, np.tile(short, (1, 4, 1)))
        np.testing.assert_array_equal(long_inputs("true256", self.p, self.calls), self.p)

    def test_window_shuffle_preserves_local_order_and_values(self):
        current = long_inputs("shuffle256", self.p, self.calls)
        np.testing.assert_array_equal(np.sort(current, axis=1), self.p)
        assert not np.any(np.all(current == self.p, axis=(1, 2)))
        np.testing.assert_array_equal(np.diff(current.reshape(6, 4, 32, 6), axis=2),
                                      np.ones((6, 4, 31, 6)))
        order = np.array([3, 0, 5, 1, 2, 4])
        np.testing.assert_array_equal(long_inputs("shuffle256", self.p[order], self.calls[order]),
                                      current[order])


if __name__ == "__main__":
    unittest.main()

