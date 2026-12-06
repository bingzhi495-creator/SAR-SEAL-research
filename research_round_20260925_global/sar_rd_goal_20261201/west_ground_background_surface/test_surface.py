import unittest
import numpy as np
from study import basis, summarize, CLOSE


class SurfaceTests(unittest.TestCase):
    def test_predicts_linear_plane_and_reverse_loses(self):
        grid = basis()
        z = 4. + 2.*grid[:,1] + 3.*grid[:,2]
        z = np.tile(z, (3,2,1))
        z[:,:,CLOSE] += 2.
        covers = np.ones((3,len(grid)),dtype=bool)
        out, info = summarize(z,covers)
        self.assertTrue(info["valid"].all())
        np.testing.assert_allclose(out[:,4:6], 0., atol=0.20)
        self.assertTrue((info["error_true"] < info["error_wrong"]).all())

    def test_invalid_fit(self):
        g = basis()
        x = np.ones((1,2,len(g)))
        bad = np.zeros((1,len(g)),dtype=bool)
        out, info = summarize(x,bad)
        self.assertFalse(info["valid"].any())
        self.assertTrue(np.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
