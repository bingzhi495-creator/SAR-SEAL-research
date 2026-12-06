import unittest

import numpy as np

from study import features, choose_supported


class LongGuardTest(unittest.TestCase):
    def test_physical_guard_and_fallback(self):
        for n in (8,32,128):
            signal = np.ones((1,n,33),dtype=complex)
            signal[0,:,16] = np.exp(2j*np.pi*np.arange(n)/8)*10
            reading=features(signal)
            self.assertEqual(reading.shape,(1,4))
            self.assertTrue(np.isfinite(reading).all())
            np.testing.assert_allclose(reading,features(signal*(2+3j)),atol=1e-9)
        rows=np.full((2,5,4),np.nan)
        rows[0,0]=5
        rows[0,2]=2
        self.assertEqual(choose_supported(rows,0)[0,0],5)
        self.assertEqual(choose_supported(rows,1)[0,0],2)
        self.assertTrue(np.isnan(choose_supported(rows,1)[1]).all())

if __name__=="__main__":
    unittest.main()
