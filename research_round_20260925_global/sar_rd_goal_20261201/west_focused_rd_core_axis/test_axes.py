import unittest

import numpy as np

from core_axes import moment, orientation


class BrightAxes(unittest.TestCase):
    def test_axial_agreement_uses_undirected_centered_shape(self):
        x = np.zeros((5, 5))
        x[2] = [0., 1., 1., 1., 0.]
        original = moment(x, 0.)
        shifted = moment(np.roll(x, 1, axis=0), 0.)
        rotated = moment(np.rot90(x), 0.)
        self.assertAlmostEqual(orientation(original, shifted)[0], 1.)
        self.assertAlmostEqual(orientation(original, rotated)[0], -1.)
        self.assertAlmostEqual(orientation(original, shifted)[2], 0.)
        self.assertAlmostEqual(np.linalg.norm(original.center - shifted.center), 20.)

    def test_constant_or_isotropic_core_does_not_invent_an_axis(self):
        x = np.ones((5, 5))
        self.assertIsNone(moment(x, 0.))
        x[:2] = 0
        x[2:] = 0
        x[2, 2] = 2
        self.assertIsNone(moment(x, 0.))

    def test_reflected_axis_matches_direct_spatial_grid_evaluation(self):
        diagonal = np.eye(5)
        skewed = diagonal + np.roll(diagonal, 1, axis=1) * .4
        r, f = moment(diagonal, 0.), moment(skewed, 0.)
        reflected = moment(np.fliplr(skewed), 0.)
        self.assertAlmostEqual(orientation(r, f)[1], orientation(r, reflected)[0])
        self.assertAlmostEqual(f.anisotropy, reflected.anisotropy)
        self.assertAlmostEqual(f.effective_cells, reflected.effective_cells)


if __name__ == "__main__":
    unittest.main()
