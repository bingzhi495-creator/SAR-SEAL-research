import unittest

import numpy as np

import study


class SubspaceTests(unittest.TestCase):
    def test_complex_signal_and_shift_control(self):
        mode = np.array([1, 1j, -1, 0, 0, 0, 0], dtype=complex) / np.sqrt(3)
        scales = np.exp(1j*np.linspace(0, 4, 20)) * np.arange(1,21)
        background = scales[:, None] * mode
        recovered, share = study.estimate_background(background)
        np.testing.assert_allclose(share, 1.)
        leave, removed = study.project_fraction(background, recovered)
        np.testing.assert_allclose(leave, 0., atol=5e-12)
        np.testing.assert_allclose(removed, 1.)
        _, rotated = study.project_fraction(background, np.roll(recovered, 2))
        self.assertTrue(np.all(rotated < .5))
        _, distinct = study.project_fraction(np.eye(7)[[-1]], recovered)
        np.testing.assert_allclose(distinct, 0.)

    def test_range_support_and_gain_invariance(self):
        cfar = study.load("west_joshi_rd_cfar_baseline/cfar.py")
        rng = np.random.default_rng(321)
        size = (3,128,97)
        traces = rng.normal(size=size) + 1j*rng.normal(size=size)
        center, support = study.stack_spectra(cfar, traces)
        self.assertEqual(center.shape, (3,2,3,7))
        self.assertEqual(support.shape, (3,2,72,7))
        original = study.physical_readout(cfar, traces)
        self.assertEqual(original.shape,(3,6))
        np.testing.assert_allclose(original, study.physical_readout(cfar,traces*2j),atol=1e-10)


if __name__=="__main__":
    unittest.main()
