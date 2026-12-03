import unittest

import numpy as np

from signal_math import chirp, doppler, matched, verify


class SignalControl(unittest.TestCase):
    def test_nominal_valid_lag_and_signed_frequency_are_reproduced(self):
        _, ref = chirp(dict(range_decimation=9, tx_pulse_start_freq=-3.e6,
                            tx_ramp_rate=8.e11, tx_pulse_length=4.e-6))
        n, lag, offset = 64, 37, -7
        sequence = np.zeros((n, 300), complex)
        phase = np.exp(2j * np.pi * offset * np.arange(n) / n)
        sequence[:, lag:lag+len(ref)] = phase[:, None] * ref
        rc = matched(sequence, ref)
        taper = np.ones(n) / np.sqrt(n)
        rd = doppler(rc, taper)
        k, r = np.unravel_index(np.argmax(abs(rd)), rd.shape)
        self.assertEqual((k - n//2, r), (offset, lag))
        facts = verify(sequence, ref, rc, taper, rd)
        self.assertEqual(facts["direct_range_checks"], 42)
        self.assertLess(facts["dft_relative_to_global_peak"], 2.e-12)


if __name__ == "__main__":
    unittest.main()
