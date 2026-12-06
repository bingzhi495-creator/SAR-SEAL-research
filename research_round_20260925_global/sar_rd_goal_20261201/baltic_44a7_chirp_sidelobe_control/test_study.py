import unittest

import numpy as np
from scipy.signal import fftconvolve

from study import cancellation, chirp_response


class TestCancellation(unittest.TestCase):
    def test_a_side_point_predicts_its_complex_range_sidelobe(self):
        tx = np.exp(2j * np.pi * .13 * np.arange(24)**2 / 24)
        kernel = chirp_response(tx)
        iq = np.zeros(100, complex)
        iq[50:74] = tx
        trace = fftconvolve(iq, tx[::-1].conj(), mode="valid")
        self.assertAlmostEqual(trace[44], kernel[len(kernel) // 2 - 6])
        half = np.stack((trace, trace * (1 - 2j)))
        true, clockwise, anticlockwise = cancellation(half, 44, kernel)
        self.assertGreater(true, 50)
        self.assertAlmostEqual(clockwise, -3.0102999566, places=6)
        self.assertAlmostEqual(anticlockwise, clockwise)

    def test_central_scatter_survives_a_side_template_with_no_central_sidelobe(self):
        half = np.ones((2, 65), dtype=complex)
        half[:, 24] = 20
        half[:, 32] = 12
        kernel = np.zeros(33)
        kernel[16] = 1
        self.assertTrue(np.allclose(cancellation(half, 32, kernel), 0))


if __name__ == "__main__":
    unittest.main()
