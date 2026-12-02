"""Check the sensitivity to assigning the same ring values to real sectors."""
import numpy as np
import unittest

from sector_probe import measure_ring


class SectorTest(unittest.TestCase):
    def test_sector_support_measures_direction_while_shuffle_preserves_power(self):
        sectors = np.repeat(np.arange(4), 16)
        power = np.zeros((2, 64))
        power[:, :16] = np.array([4, 8])[:, None]
        centre = [6, 10]
        normal, direction, shuffled = measure_ring(power, sectors, centre, np.random.default_rng(17))
        np.testing.assert_allclose(normal - direction, [0, 0])
        self.assertTrue(np.all(shuffled >= direction))
        self.assertTrue(np.isfinite(shuffled).all())


if __name__ == "__main__":
    unittest.main()

