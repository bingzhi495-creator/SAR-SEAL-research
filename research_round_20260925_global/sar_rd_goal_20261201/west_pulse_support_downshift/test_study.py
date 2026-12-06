from unittest import TestCase,main
import numpy as np
from study import full_and_finite


class Support(TestCase):
    def test_boundaries_two_real_halves_and_width(self):
        def good(t,x):
            return (t>=0)&(t<72)&(x==1)
        raw = np.ones((72,2),complex)
        raw[47,1] = np.nan
        available = full_and_finite(raw,good,np.array([10,20,42,62]),np.ones(4,dtype=int),16)
        np.testing.assert_array_equal(available,[True,True,False,True])
        available = full_and_finite(raw,good,np.array([10,20,42,62]),np.ones(4,dtype=int),32)
        np.testing.assert_array_equal(available,[False,True,False,False])
        raw[:16,1]=0
        self.assertFalse(full_and_finite(raw,good,np.array([16]),np.array([1]),16)[0])


if __name__=="__main__":
    main()
