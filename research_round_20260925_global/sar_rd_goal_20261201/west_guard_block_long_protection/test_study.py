import unittest
import numpy as np

from study import restore


class RestoreTest(unittest.TestCase):
    def test_only_proposes_restoration_in_common_support(self):
        drop=np.array([True,True,False,True])
        value=np.array([11.,12.,15.,4.])
        control=np.array([1.,np.nan,5.,16.])
        self.assertEqual(restore(drop,value,control,6).tolist(),[True,False,False,False])
        self.assertFalse(restore(drop,value,control,None).any())

if __name__=="__main__":
    unittest.main()
