"""A stationary facility and a persistent separate component share the same aperture."""
import unittest

import numpy as np

from study import evidence


class FixedFrequencyEvidence(unittest.TestCase):
    def test_persistent_station_and_candidate_nonzero_are_separated(self):
        time = np.arange(64)
        station = np.ones(64, dtype=complex)
        tone = np.exp(2j * np.pi * time / 8)
        forms = np.stack((np.stack((station, station)), np.stack((tone, station)),
                          np.stack((np.r_[tone[:32], tone[:32].conj()], station)),
                          np.stack((station, np.exp(2j * np.pi * time / 4)))))
        observed = evidence(forms)
        self.assertEqual(observed.tolist(), [[True, False, False], [True, True, False],
                                             [True, False, False], [False, False, True]])
        np.testing.assert_array_equal(evidence(forms * (2 + 3j)), observed)


if __name__ == "__main__":
    unittest.main()
