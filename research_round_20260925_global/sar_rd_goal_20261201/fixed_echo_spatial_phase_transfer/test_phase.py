import unittest
import numpy as np

from study import phase_readouts


class HeldPhaseTests(unittest.TestCase):
    def test_aligned_spatial_template_exceeds_rotation(self):
        y = np.broadcast_to(np.ones((64, 5), dtype=complex), (1, 64, 5)).copy()
        exact = phase_readouts(y)[0]
        np.testing.assert_allclose(exact, [1., 1., 0., 1.], atol=1e-14)
        altered = y.copy()
        altered[:, 32:] *= np.exp(2j * np.pi * np.arange(5) / 5)
        np.testing.assert_allclose(phase_readouts(altered)[0], [1., 0., .5, 1.], atol=1e-14)
        np.testing.assert_allclose(phase_readouts(altered * (2+4j)), phase_readouts(altered), atol=1e-14)
        np.testing.assert_allclose(phase_readouts(np.roll(altered, 32, axis=1)), phase_readouts(altered), atol=1e-14)


if __name__ == "__main__":
    unittest.main()
