import unittest

import numpy as np
from scipy.ndimage import gaussian_filter

from register import Tile, held, translated_template
from shapely import box


class RegistrationTest(unittest.TestCase):
    def test_held_out_patch_recovers_translation_and_challenges_mirror(self):
        canvas = gaussian_filter(np.random.default_rng(27).normal(size=(180, 180)), 1)
        tile = canvas[40+5:140+5, 39-7:139-7].copy()
        result = translated_template(tile, canvas, 39, 40)
        self.assertEqual(result["delta_xy"], [-7, 5])
        self.assertGreater(result["peak"], .99)
        self.assertLess(result["mirror_peak"], result["peak"]-.2)

    def test_held_out_geolocation_accepts_batch_shaped_pair(self):
        canvas = gaussian_filter(np.random.default_rng(27).normal(size=(180, 180)), 1)
        shot = Tile(39, 40, canvas[45:145, 32:132].copy(), False)
        projection = lambda yx: np.asarray(yx).reshape(-1, 2)[:, ::-1] * 1e-4
        r = held(shot, canvas, canvas.shape, np.eye(3), projection, box(-1, -1, 1, 1))
        self.assertEqual(r["status"], "admitted")
        self.assertEqual(r["delta_xy"], [-7, 5])
