import unittest

import numpy as np

from study import PULSES, canonical_phases, readout


class CrossfitTest(unittest.TestCase):
    def test_held_coherence_recovers_true_phase_shape(self):
        time = np.arange(PULSES)
        u = (time - (PULSES - 1)/2)/((PULSES - 1)/2)
        offset = np.arange(13) - 6
        profile = np.exp(-offset**2/3)
        static = np.ones((PULSES, 1), dtype=complex)*profile[None, :]
        moving = np.exp(2j*np.pi*(19*time/512 + u**2))
        dynamic = moving[:, None]*profile[None, :]
        bank = canonical_phases()
        a, b = readout(np.stack((static, dynamic)), bank)
        self.assertAlmostEqual(a[0], 1., places=12)
        self.assertLess(a[1], 1. - .02)
        self.assertLess(b[0], .65)
        self.assertAlmostEqual(b[1], 1., places=12)
        self.assertLess(b[2], .9)
        np.testing.assert_allclose(readout(np.stack((static, dynamic))*7j, bank),
                                   np.stack((a, b)), rtol=1e-9, atol=1e-10)


if __name__ == "__main__":
    unittest.main()

