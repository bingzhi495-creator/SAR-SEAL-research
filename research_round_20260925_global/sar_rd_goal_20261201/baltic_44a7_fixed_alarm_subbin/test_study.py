import unittest

import numpy as np

from study import peak_offsets


class PeakWindowTests(unittest.TestCase):
    def test_fractional_axes_and_nonmaximum_are_kept_separate(self):
        f, r = np.meshgrid(np.array([-1., 0., 1.]), np.array([-1., 0., 1.]), indexing="ij")
        power = np.exp(3. - 2*(f-.27)**2 - (r+.38)**2)
        measured = peak_offsets(power)
        np.testing.assert_allclose(measured, [.27, -.38])
        power[2, 1] = power[1, 1] * 1.1
        self.assertEqual(peak_offsets(power), (None, measured[1]))

    def test_invalid_inputs_and_flat_axis_fall_back(self):
        values = np.ones((3, 3))
        values[1, 0] = np.nan
        self.assertEqual(peak_offsets(values), (None, None))
        self.assertEqual(peak_offsets(values[:, :2]), (None, None))


if __name__ == "__main__":
    unittest.main()
