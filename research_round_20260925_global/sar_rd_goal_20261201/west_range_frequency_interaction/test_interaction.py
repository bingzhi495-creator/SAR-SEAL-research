"""Check the joint statistic on tables with known marginal behaviour."""

import unittest
import numpy as np
from extract import table_features, paired_arms


class NativeCouplingTests(unittest.TestCase):
    def test_separable_table_has_no_interaction(self):
        a=np.arange(1.,10.)
        table=(a[:,None]*a[None,:])[None]
        self.assertAlmostEqual(float(table_features(table)[0,2]),0.,places=12)
        np.testing.assert_allclose(table_features(table),table_features(table*1000.),atol=1e-12)

    def test_joint_energy_exceeds_marginal_product(self):
        a=np.ones((1,9,9))
        a[:,3:6,3:6]=15.
        self.assertGreater(float(table_features(a)[0,2]),.2)

    def test_alternatives_preserve_marginal_slots(self):
        first=np.arange(12.).reshape(2,2,3)
        second=first+1.
        f=paired_arms(first,second)
        np.testing.assert_array_equal(f[:,0,:2],f[:,1,:2])
        np.testing.assert_array_equal(f[:,0,:2],f[:,2,:2])
        np.testing.assert_array_equal(f[:,0,2:],np.zeros((2,2)))


if __name__=="__main__":
    unittest.main()


