import unittest
import numpy as np
from study import pulse_statistics

class PhaseTest(unittest.TestCase):
    def test_held_measured_carrier_and_shared_amplitude(self):
        t = np.arange(32)
        live = np.exp(2j*np.pi*4*t/32)
        switched = live.copy()
        switched[16:] = np.exp(-2j*np.pi*4*t[16:]/32)
        z = np.stack((live,switched))
        actual, shifted = pulse_statistics(z)
        self.assertGreater(actual[0,2], .999)
        self.assertLess(actual[1,2], .02)
        self.assertLess(shifted[0,2], .02)
        np.testing.assert_allclose(actual, pulse_statistics(z*(2j-3))[0], atol=1e-12)
        np.testing.assert_array_equal(actual[:,:2], shifted[:,:2])

if __name__ == "__main__":
    unittest.main()
