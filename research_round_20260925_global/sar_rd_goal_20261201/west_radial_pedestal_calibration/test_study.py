import unittest

import numpy as np

from study import radial_scores, risk


class PedestalTests(unittest.TestCase):
    def test_pedestal_sign_and_masks(self):
        center = np.full((1, 2, 9), 5.)
        mask = np.ones((1, 100), dtype=bool)
        near = np.full((1, 2, 100), 3.)
        far = np.full((1, 2, 100), 1.)
        got = radial_scores(center, ((near, mask), (far, mask)))
        np.testing.assert_allclose(got, [[0, 8, 8, 16]])
        np.testing.assert_allclose(radial_scores(center + 10., ((near + 10., mask), (far + 10., mask))), got)

    def test_unlabelled_do_not_automatically_count_as_negative(self):
        values = risk({'explicit_nonship': 5, 'unmatched': 10}, {'explicit_nonship': 4, 'unmatched': 6})
        self.assertEqual(values['0.0']['false_alert_reduction'], 5.)
        self.assertEqual(values['1.0']['false_alert_reduction'], 1.)
        self.assertEqual(values['1.0']['removed_potentially_true_alerts'], 4.)


if __name__ == '__main__':
    unittest.main()
