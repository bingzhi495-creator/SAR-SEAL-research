import unittest

import numpy as np

from footprint import energy, footprint_counts


class FocusTests(unittest.TestCase):
    def test_touched_ranges_and_full_row_read_have_different_cost(self):
        used = np.zeros((4, 8), dtype=bool)
        used[0, [1, 2, 6]] = True
        used[2, [0, 1]] = True
        self.assertEqual(footprint_counts(used), (5, 8, 2, 3))
        self.assertEqual(footprint_counts(np.zeros_like(used)), (0, 0, 0, 0))

    def test_a_matching_phasor_concentrates_a_chirped_target(self):
        slow_time = np.arange(256) - 127.5
        phase = slow_time*.2 + .002*slow_time**2
        samples = np.exp(2j*np.pi*phase)
        actual = energy(samples[None,:],phase[None,:])[0]
        taper = np.hanning(256)
        self.assertAlmostEqual(actual[1], taper.sum()**2/sum(taper**2))
        self.assertLess(actual[2], actual[1]/10)


if __name__ == "__main__":
    unittest.main()
