"""Analytic checks for disjoint-window parent residuals."""
import unittest

import numpy as np

from parent_model import point_atom, validate_hypotheses


class ParentModelTest(unittest.TestCase):
    def test_predictive_parent_and_independent_center(self):
        t = np.arange(-64, 64)
        cols = np.arange(-12, 13)
        candidate = point_atom(cols, .17 + t * .001, .0009 * t**2)
        parent = point_atom(cols, 4.1 + t * .003, .0009 * t**2 + .11 * t)
        mirror = point_atom(cols, 4.1 - t * .003, .0009 * t**2 - .11 * t)
        region = abs(cols[None, :] - (.17 + t[:, None] * .001)) <= 1.5
        fit_outer = ~region
        both = validate_hypotheses(4j * parent + 1.8 * candidate, candidate,
                                   parent[None], mirror[None], fit_outer, region)
        only = validate_hypotheses(4j * parent, candidate, parent[None], mirror[None], fit_outer, region)
        self.assertLess(only['real_parent_candidate_residual'][0], .001)
        self.assertGreater(only['mirror_parent_candidate_residual'][0], .99)
        self.assertGreater(both['real_center_increment'][0], .99)
        self.assertLess(both['real_parent_error'][0], both['mirror_parent_error'][0])

    def test_symmetric_dictionary_uses_same_selected_site_in_control(self):
        t = np.arange(-64, 64)
        cols = np.arange(-8, 9)
        center = point_atom(cols, np.zeros_like(t), .0007 * t**2)
        plus = point_atom(cols, np.full(t.shape, 4.2), .0007 * t**2 + .08 * t)
        minus = point_atom(cols, np.full(t.shape, 4.2), .0007 * t**2 - .08 * t)
        center_mask = np.broadcast_to(abs(cols) <= 1, center.shape)
        result = validate_hypotheses(2 * minus, center, np.stack((plus, minus)),
                                    np.stack((minus, plus)), ~center_mask, center_mask)
        np.testing.assert_allclose(result["real_parent_error"], 0., atol=1e-12)
        self.assertTrue((result["mirror_parent_error"] > .9).all())


if __name__ == '__main__':
    unittest.main()
