from unittest import TestCase, main
import numpy as np

from study import spectral_readout


class HeldCarrierTest(TestCase):
    def test_frequency_held_out_and_wrong_frequency_use_same_complex_values(self):
        for size in (16, 32, 64):
            t = np.arange(size)
            line = np.exp(2j*np.pi*11*t/128)
            split = line.copy()
            split[size//2:] = np.exp(2j*np.pi*43*t[size//2:]/128)
            data = np.stack((line, split))
            out = spectral_readout(data)
            self.assertGreater(out[0,0], .99999)
            self.assertLess(out[0,1], .01)
            self.assertLess(out[0,2], .01)
            self.assertLess(out[1,0], .01)
            self.assertGreater(out[1,2], .99999)
            self.assertLess(out[1,1], .01)
            np.testing.assert_allclose(spectral_readout(data*(16.-11.j)),out,atol=1e-12)


if __name__=="__main__":
    main()
