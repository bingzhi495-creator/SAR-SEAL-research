import unittest
import numpy as np
from weak_rank import candidates, spectrum, rank_summary, overlaps

class WeakSupportTest(unittest.TestCase):
    def test_controls_respect_all_authored_supports(self):
        truth = (150, 220, 100, 141)
        other = (221, 340, 60, 160)
        group = candidates(truth, [truth, other], (600, 512))
        self.assertEqual(group[0][0], "authored")
        for name, rect in group[1:]:
            self.assertFalse(any(overlaps(rect, b) for b in [truth, other]))
            self.assertEqual((rect[1] - rect[0], rect[3] - rect[2]), (64, 32))
        self.assertNotIn("time_after", [x[0] for x in group])

    def test_known_tone_and_tied_rank(self):
        pulse = np.exp(2j * np.pi * 8 * np.arange(64) / 64)
        spec = spectrum(np.tile(pulse[:, None], (1, 32)))
        self.assertEqual(int(spec[:, 0].argmax()), 40)
        s = rank_summary([1, 1, 0], ["authored","time_before","range_left"])
        self.assertAlmostEqual(s["pair_win"], .75)
        self.assertAlmostEqual(s["rank1"], .5)

if __name__ == "__main__":
    unittest.main()