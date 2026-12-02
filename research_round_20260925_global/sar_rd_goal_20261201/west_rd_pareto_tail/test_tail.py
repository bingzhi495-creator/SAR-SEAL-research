"""Check analytical tail law and a distinct data segment for fit and test."""
import unittest

import numpy as np

from tail import excess, local_model, neglog_survival, predicted


class TestTail(unittest.TestCase):
    def test_survival_agrees_with_analytical_gpd(self):
        x = np.array([0., 1., 2., 10.])
        a = 0.45
        expected = np.log1p(a * x / 3.) / a
        np.testing.assert_allclose(neglog_survival(x, 3., a), expected)
        np.testing.assert_array_equal(neglog_survival(x, 3., 0.), x / 3.)
        np.testing.assert_allclose(excess(np.array([0., 10., 20.]), 10.), [-.9, 0., 9.])

    def test_models_share_body_and_tail_is_monotone(self):
        train = np.linspace(-20., 20., 100)
        tested = np.array([-30., 0., 20., 30., 55.])
        model = local_model(train)
        p = predicted(model, tested, .45)
        exp = predicted(model, tested, 0.)
        rank = predicted(model, tested)
        np.testing.assert_array_equal(p[:2], rank[:2])
        np.testing.assert_array_equal(exp[:2], rank[:2])
        self.assertTrue(np.all(np.diff(p) < 0.))
        self.assertGreater(p[-1], exp[-1])
        self.assertTrue(np.isfinite(p).all())


if __name__ == "__main__":
    unittest.main()