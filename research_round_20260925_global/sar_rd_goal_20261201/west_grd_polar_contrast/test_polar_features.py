"""Analytic checks for paired GRD polarization features."""
import unittest

import numpy as np

from polar_features import MARGINAL_FIELDS, MIRROR_FIELDS, PAIR_FIELDS, paired


def ground_offsets():
    axis = np.arange(-160, 161, 20)
    x, y = np.meshgrid(axis, axis)
    disk = np.column_stack((x.ravel(), y.ravel()))
    disk = disk[(disk ** 2).sum(axis=1) <= 160 ** 2]
    angle = np.arange(24) * (2 * np.pi / 24)
    radial = np.column_stack((np.cos(angle), np.sin(angle)))
    return np.vstack((disk, *(r * radial for r in (240, 300, 360))))


class PolarFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.offsets = ground_offsets()
        self.index = {tuple(p): i for i, p in enumerate(self.offsets)}

    def test_colocated_scatterer_and_reflected_control(self):
        vv = np.full((1, len(self.offsets)), 20., dtype=np.float32)
        vh = np.full(vv.shape, 5., dtype=np.float32)
        vv[0, self.index[40, 0]] += 7.
        vv[0, self.index[-40, 0]] += 2.
        vh[0, self.index[40, 0]] += 10.
        vh[0, self.index[-40, 0]] += 1.
        result = paired(vv, vh, self.offsets, ctrl=True)
        self.assertTrue(result["ready"][0])
        for key, exact in (("vh_peak_db", 10.), ("vv_peak_db", 7.),
                           ("vh_background_db", 5.), ("vv_background_db", 20.),
                           ("vv_minus_vh_at_vh_peak_db", -3.), ("vv_minus_vh_at_vv_peak_db", -3.),
                           ("vv_minus_vh_at_vh_peak_db_mirror", -8.),
                           ("vv_minus_vh_at_vv_peak_db_mirror", 6.),
                           ("min_peak_db", 7.), ("min_peak_db_mirror", 2.),
                           ("local_overlap", 1.), ("local_overlap_mirror", 0.),
                           ("vh_peak_mirror_separation_m", 80.), ("vv_peak_mirror_separation_m", 80.)):
            self.assertEqual(result[key][0], exact, key)
        self.assertGreater(result["local_r"][0], result["local_r_mirror"][0])

    def test_common_support_drops_both_reflected_cells(self):
        vv = np.zeros((1, len(self.offsets)), dtype=np.float32)
        vh = np.zeros_like(vv)
        vv[0, self.index[20, 0]] = np.nan
        vv[0, self.index[-20, 0]] = 16.
        vh[0, self.index[-20, 0]] = 17.
        vv[0, self.index[40, 0]] = vh[0, self.index[40, 0]] = 8.
        result = paired(vv, vh, self.offsets, ctrl=True)
        self.assertTrue(result["ready"][0])
        self.assertAlmostEqual(result["disk_fraction"][0], 195 / 197)
        self.assertAlmostEqual(result["local_fraction"][0], 27 / 29)
        self.assertEqual(result["vh_peak_db"][0], 8.)
        self.assertEqual(result["vv_peak_db"][0], 8.)
        self.assertEqual(result["local_overlap"][0], 1.)
        self.assertEqual(result["local_overlap_mirror"][0], 0.)
        self.assertEqual(result["vv_bright_cells"][0], 1.)
        self.assertEqual(result["vh_bright_cells"][0], 1.)

    def test_channel_gain_only_moves_its_background(self):
        vv = np.full((1, len(self.offsets)), 4., dtype=np.float32)
        vh = np.full_like(vv, 11.)
        vv[0, self.index[0, 0]] += 8.
        vh[0, self.index[0, 0]] += 7.
        original = paired(vv, vh, self.offsets, ctrl=True)
        changed = paired(vv + 12, vh - 6, self.offsets, ctrl=True)
        for name in (*MARGINAL_FIELDS, *PAIR_FIELDS, *MIRROR_FIELDS):
            if not name.endswith("background_db"):
                np.testing.assert_array_equal(original[name], changed[name])
        self.assertEqual(changed["vv_background_db"][0], 16.)
        self.assertEqual(changed["vh_background_db"][0], 5.)
        self.assertEqual(changed["vh_peak_mirror_separation_m"][0], 0.)
        self.assertEqual(changed["local_overlap"][0], changed["local_overlap_mirror"][0])

    def test_incomplete_local_support_and_center_remain_missing(self):
        vv = np.zeros((4, len(self.offsets)), dtype=np.float32)
        vh = np.zeros_like(vv)
        vv[1, self.index[0, 0]] = np.nan
        vv[2, [self.index[20, 0], self.index[20, 20]]] = np.nan
        vv[3, -8:] = np.nan
        ordinary = paired(vv, vh, self.offsets)
        control = paired(vv, vh, self.offsets, ctrl=True)
        np.testing.assert_array_equal(control["ready"], [True, False, False, False])
        for key in ordinary:
            np.testing.assert_array_equal(ordinary[key], control[key])
        for key in (*PAIR_FIELDS, *MIRROR_FIELDS):
            self.assertEqual(control[key][0], 0.)
            self.assertTrue(np.isnan(control[key][1:]).all())


if __name__ == "__main__":
    unittest.main()
