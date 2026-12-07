import unittest
import numpy as np

from study import attachment, preserve_marginals


class TopologyTests(unittest.TestCase):
    def test_path_checks_connectivity_in_both_axes(self):
        p = np.zeros((17,33))
        p[8,16:] = .52
        p[8,16] = 1.
        self.assertAlmostEqual(attachment(p,16), .5)
        p[8,23] = 0.
        self.assertEqual(attachment(p,16), 0.)

    def test_control_keeps_all_row_column_energy_and_central_data(self):
        p = np.random.default_rng(92).uniform(size=(17,33))
        q = preserve_marginals(p, 1)
        np.testing.assert_allclose(q.sum(0),p.sum(0))
        np.testing.assert_allclose(q.sum(1),p.sum(1))
        np.testing.assert_array_equal(q[:,15:18],p[:,15:18])
        self.assertTrue(np.min(q)>=0)
        self.assertGreater(np.max(abs(q-p)),.2)


if __name__ == "__main__":
    unittest.main()

