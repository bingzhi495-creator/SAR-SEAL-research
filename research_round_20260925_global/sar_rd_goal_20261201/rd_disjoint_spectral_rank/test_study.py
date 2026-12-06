import unittest
import numpy as np

from study import feature_sets


class AlignmentTest(unittest.TestCase):
    def test_known_chirp_aligns_disjoint_looks(self):
        t = np.arange(128)-63.5
        r = np.arange(33)-16
        wave = np.exp(1j * np.pi * 2 * (t / 40)**2)
        center = 1 + 9*np.exp(-(r/4)**2)
        signal = wave[:,None]*center
        result = feature_sets(signal, 2)
        self.assertGreater(result["signed"][4], .96)
        self.assertGreater(result["signed"][4], result["opposite"][4]+.4)
        for mode in ("signed","opposite","zero","average"):
            self.assertEqual(len(result[mode]), 9)
            np.testing.assert_allclose(feature_sets(3*signal,2)[mode], result[mode], atol=1e-6)
        np.testing.assert_allclose(feature_sets(signal,0)["signed"], feature_sets(signal,0)["zero"])


if __name__ == "__main__":
    unittest.main()
