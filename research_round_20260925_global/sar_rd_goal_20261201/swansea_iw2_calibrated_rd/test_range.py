"""Physical regressions for the restored range and Doppler chain."""

import unittest

import numpy as np

from measure import compress, load


class RangeCompressionTest(unittest.TestCase):
    def test_public_celtic_reader_loads_from_analysis_entry_point(self):
        archive = load("celtic_reader_test", "celtic_82c1_georeferenced_rd", "measure.py")
        self.assertTrue(archive.sources.RAW.endswith("_82C1.SAFE"))

    def test_known_echo_delay_and_doppler_recoverable(self):
        rng = np.random.default_rng(612)
        template = rng.normal(size=31) + 1j * rng.normal(size=31)
        template /= np.linalg.norm(template)
        iq = np.zeros((64, 181), dtype=np.complex128)
        delay, doppler = 67, -5
        phase = np.exp(2j * np.pi * doppler * np.arange(len(iq)) / len(iq))
        iq[:, delay:delay + len(template)] = phase[:, None] * template[None, :]
        rc, rd, proof = compress(iq, template)
        row, col = np.unravel_index(np.argmax(abs(rd)), rd.shape)
        self.assertEqual((row, col), (len(iq) // 2 + doppler, delay))
        np.testing.assert_allclose(rc[:, delay], phase)
        self.assertLess(proof["direct_time_relative_error"], 1e-12)
        self.assertLess(proof["relative_parseval_error"], 1e-12)

    def test_no_complete_chirp_measurement_rejected(self):
        with self.assertRaises(ValueError):
            compress(np.ones((64, 10)), np.ones(11))


if __name__ == "__main__":
    unittest.main()
