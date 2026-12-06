import unittest
import numpy as np
from study import spectral_power

class SameSupportTest(unittest.TestCase):
    def test_one_block_is_equal_and_long_coherence_has_a_phase_control(self):
        phases = np.ones((128,1),complex)
        tones = np.zeros(1)
        trace = np.ones((128,1),complex)
        local, split = spectral_power(trace[:64],phases[:64],tones)
        np.testing.assert_allclose(local,split)
        trace[64:] = -1
        local, split = spectral_power(trace,phases,tones)
        self.assertLess(float(local[0,0]),1e-10)
        self.assertGreater(float(split[0,0]),40.)
