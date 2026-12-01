import unittest
import numpy as np
from frames import analyze, synthesize


class LocalFrames(unittest.TestCase):
    def test_boundaries_and_incomplete_last_hop(self):
        rng=np.random.default_rng(12)
        for n in (1,16,17,63,64,65,167,629):
            z=(rng.normal(size=(n,4))+1j*rng.normal(size=(n,4))).astype(np.complex64)
            spec,centers=analyze(z)
            np.testing.assert_allclose(synthesize(spec,centers,n),z,rtol=1.e-5,atol=1.e-6)

    def test_same_power_different_coherent_response(self):
        a=np.zeros((180,1),np.complex64)
        a[[32,137],0]=1
        b=a.copy()
        b[137,0]=-1
        x,t=analyze(a)
        y,_=analyze(b)
        np.testing.assert_array_equal(abs(x)**2,abs(y)**2)
        self.assertEqual((abs(a.sum()),abs(b.sum())),(2,0))
        with self.assertRaises(ValueError):
            synthesize(abs(x)**2,t,len(a))
        with self.assertRaises(ValueError):
            synthesize(x[:-1],t[:-1],len(a))


if __name__=="__main__":
    unittest.main()
