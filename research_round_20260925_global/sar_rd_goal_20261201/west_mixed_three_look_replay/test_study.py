"""Check the reduced observation rule against the registered five-view implementation."""
import os
from pathlib import Path
import runpy
import unittest

import numpy as np

from west_same_track_readback import measure_same, withdrawal

BASE = Path(os.environ.get("SAR_RD_PUBLIC", Path(__file__).resolve().parent.parent))


class SameTrackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.diag = runpy.run_path(str(BASE / "west_opposite_track_measured/diagnose.py"))
        cls.offsets = cls.diag["sampling_offsets"]()
        rng = np.random.default_rng(33)
        cls.views = rng.normal(0, 5, (3, 7, len(cls.offsets))).astype(np.float32)
        cls.views[:, -1, :] = np.nan
        cls.center = cls.diag["layout"](cls.offsets)[0][0]
        cls.views[1, 0, cls.center] = np.nan

    def test_three_views_preserve_original_values_at_equal_support(self):
        full = np.concatenate((self.views, self.views[:2]))
        old_ready, expected = self.diag["measure"](full)
        ready, obs = measure_same(self.diag, self.views)
        np.testing.assert_equal(ready, old_ready)
        np.testing.assert_equal(obs["real"], expected["same"])
        np.testing.assert_equal(obs["rotated"], expected["same_rotated"])

    def test_missing_current_center_can_never_trigger(self):
        bad = self.views[:2].copy()
        bad[0, :, self.center] = np.nan
        ready, obs = measure_same(self.diag, bad)
        self.assertFalse(ready.any())
        for values in obs.values():
            for outcome in withdrawal(ready, values, np.ones(len(ready)), 0).values():
                self.assertFalse(outcome.any())

    def test_soft_demotion_and_hard_boundary(self):
        values = np.array([[8.,1.,0.],[16.,1.,0.],[18.,1.,0.],[20.,0.,0.]])
        masks = withdrawal(np.array([1,1,0,1], dtype=bool), values, np.ones(4), .5)
        np.testing.assert_equal(masks["hard"], [1,1,0,0])
        np.testing.assert_equal(masks["soft"], [0,1,0,0])


if __name__ == "__main__":
    unittest.main()
