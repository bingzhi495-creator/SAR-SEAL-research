import unittest

import numpy as np

from fringe import curvature_features, stencil


class FringeTest(unittest.TestCase):
    def test_plane_zero_and_axis_specific_ridge(self):
        axes = np.eye(2)
        rc = np.stack([stencil(axes[0]), stencil(axes[1])])
        plane = 4 + 2 * rc[..., 0] - rc[..., 1]
        samples = np.stack([plane, plane], axis=1)[None]
        np.testing.assert_allclose(curvature_features(samples), 0)
        ridge = (abs(rc[..., 1]) < 0.1).astype(float)
        samples = np.stack([ridge, ridge], axis=1)[None]
        observed = curvature_features(samples)
        self.assertGreater(observed[0, 2, 0], observed[0, 1, 0])
        self.assertEqual(observed[0, 2, 0], 1.)


if __name__ == "__main__":
    unittest.main()
