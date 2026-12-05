from unittest import TestCase

import numpy as np

from envelope import fit_envelope, margins


class TestNegativeEnvelope(TestCase):
    def test_dominated_anchor_does_not_change_margin(self):
        group = np.zeros(3, dtype=int)
        x = np.array([[0., 0.], [1., 2.], [2., 1.]])
        live = np.array([[.5, .5], [2., 2.], [3., 3.]])
        bank = fit_envelope(x, group, np.ones(3, dtype=bool))
        anchors, scale = bank[0]
        self.assertEqual(len(anchors), 2)
        expected = np.max((live[:, None, :] - x[None, :, :]) / scale, axis=2).min(axis=1)
        scored = margins(live, group, bank)
        np.testing.assert_allclose(scored, expected)
        self.assertLess(scored[0], 0)
        self.assertGreater(scored[-1], 0)

    def test_uses_only_available_axes_and_abstains_on_unseen_support(self):
        x = np.array([[0., np.nan], [1., np.nan], [2., np.nan]])
        bank = fit_envelope(x, np.array([1, 1, 1]), np.array([True, True, False]))
        live = np.array([[1., np.nan], [3., np.nan], [100., 2.]])
        scored = margins(live, np.array([1, 1, 2]), bank)
        self.assertEqual(scored[0], 0.)
        self.assertGreater(scored[1], 0.)
        self.assertEqual(scored[2], -np.inf)

    def test_rejects_changed_missingness_within_a_known_group(self):
        bank = fit_envelope(np.array([[1., np.nan]]), np.array([1]), np.array([True]))
        with self.assertRaisesRegex(ValueError, "availability"):
            margins(np.array([[2., 0.]]), np.array([1]), bank)
