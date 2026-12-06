import unittest

import numpy as np

from study import layers, registered_rule


class DepthCohortTests(unittest.TestCase):
    def test_bands_include_boundaries_and_missing(self):
        result = layers(np.array([0.,2.,-1.,-25.,-50.,-100.,-200.,-201.,np.nan]))
        self.assertEqual(result.tolist(),[0,0,1,1,2,3,4,5,-1])

    def test_rule_cannot_delete_facility_or_missing_equal_support(self):
        data = np.array([[2.2,-2.,-3.],[-201.,-3.,-4.],[-4.,1.,0.],[-1.,np.nan,0.]])
        scope = np.array([True,True,False,False])
        np.testing.assert_array_equal(registered_rule(data,scope,0,-50),[True,False,False,False])
        np.testing.assert_array_equal(registered_rule(data,scope,1,-50),[True,True,False,False])


if __name__=="__main__":
    unittest.main()
