import unittest
import numpy as np

from diagnostic import inverse_quad, support_cells


class GeometryTests(unittest.TestCase):
    def test_bilinear_roundtrip_with_outside_points(self):
        lat = np.array([0.2, 0.25, 0.4, 0.35])
        lon = np.array([1., 1.2, 1.19, 0.985])
        u = np.array([0., 1., .43, .58, -.1, 1.11])
        v = np.array([0., 1., .13, .84, 1.12, -.08])
        weights = np.stack(((1-v)*(1-u), (1-v)*u, v*u, v*(1-u)))
        row, col = inverse_quad(lat, lon, lat@weights, lon@weights)
        np.testing.assert_allclose(row, v*511, atol=1e-10)
        np.testing.assert_allclose(col, u*511, atol=1e-10)


    def test_exact_hundred_cell_support_and_all_four_subcells(self):
        raw = np.zeros((21,21),dtype=bool)
        raw[5:15,5:15] = True
        native = raw.repeat(2,axis=0).repeat(2,axis=1)
        coarse,scorable = support_cells(native,raw.shape)
        np.testing.assert_array_equal(coarse,raw)
        self.assertEqual(np.count_nonzero(scorable),100)
        native[10,10] = False
        coarse,scorable = support_cells(native,raw.shape)
        self.assertEqual(np.count_nonzero(coarse),99)
        self.assertFalse(scorable.any())


if __name__ == "__main__":
    unittest.main()
