import unittest
import numpy as np

from study import MASKS, if_reachable, pulse_scores


class PulseBlockTests(unittest.TestCase):
    def test_equal_counts_and_exactly_one_membership(self):
        self.assertEqual(MASKS.shape,(2,4,32))
        np.testing.assert_array_equal(MASKS.sum(axis=2),np.full((2,4),24))
        np.testing.assert_array_equal(MASKS.sum(axis=1),np.full((2,32),3))

    def test_stable_tone_and_block_support(self):
        phase = np.exp(2j*np.pi*7*np.arange(64)/128)
        stable = pulse_scores(phase[None,:])[0]
        self.assertLess(max(stable),1e-12)
        hit = np.tile(np.r_[np.ones(8),np.zeros(24)],2)*phase
        result = pulse_scores(hit[None,:])[0]
        self.assertGreater(result[0],0.2)
        self.assertLess(result[1],1e-12)
        self.assertAlmostEqual(result[2],.75)
        np.testing.assert_allclose(pulse_scores(hit[None,:]*(1+5j))[0], result, atol=1e-12)
        np.testing.assert_allclose(pulse_scores(np.roll(hit,32)[None,:])[0], result, atol=1e-12)


    def test_persistent_tones_at_different_frequencies_is_a_confound(self):
        t = np.arange(32)
        waveform = np.r_[np.ones(32),np.exp(2j*np.pi*2*t/128)]
        continuous, interleaved, amplitude = pulse_scores(waveform[None,:])[0]
        self.assertGreater(continuous, .08)
        self.assertLess(interleaved, .002)
        self.assertLess(amplitude,1e-12)


    def test_unreachable_recall_has_no_working_point(self):
        self.assertIsNone(if_reachable(None,132))
        self.assertIsNone(if_reachable({"tp":131},132))
        self.assertEqual(if_reachable({"tp":132,"fp":88},132),{"tp":132,"fp":88})


if __name__=="__main__":
    unittest.main()
