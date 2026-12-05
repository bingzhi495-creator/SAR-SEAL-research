import unittest

import numpy as np

from study import sector, areas, angular


class BackgroundTest(unittest.TestCase):
    def test_annulus_matches_brute_force(self):
        y, x = np.mgrid[:151, :151]
        mask = (x+y) % 5 != 0
        point = np.array([[76, 68], [62, 64]])
        out = areas(point, {(0, 0):mask})
        for i, (r, c) in enumerate(point):
            dist = (y-r)**2 + (x-c)**2
            a = sector(y-r, x-c)
            for j, (lo, hi) in enumerate(((12, 30), (30, 60))):
                got = np.bincount(a[mask & (dist > lo**2) & (dist <= hi**2)], minlength=8)
                np.testing.assert_array_equal(out[i, j], got)

    def test_exposure_null_and_angular_control(self):
        area = np.tile(np.arange(1, 9), (2, 2, 1))
        mark = area.astype(float)*.25
        mark[1, :, 0] += 5
        norm, correct, shifted = angular(mark, area)
        np.testing.assert_allclose(norm[0], [0., 0.], atol=1e-12)
        self.assertAlmostEqual(correct[1], 1.)
        self.assertLess(shifted[1], correct[1])
        np.testing.assert_allclose([correct[0], shifted[0]], [0., 0.], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
