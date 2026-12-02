import unittest
import numpy as np
from join_alarm import intersects, strict_age, annual_window


class CatalogueTests(unittest.TestCase):
    def test_month_censored_relative_to_fit_and_application(self):
        self.assertTrue(strict_age((0,0,"2019,2020",None,None),202008))
        self.assertFalse(strict_age((0,0,"2019,2020","202007",None),202008))
        self.assertFalse(strict_age((0,0,"2019,2020","202001","202008"),202008))
        self.assertFalse(strict_age((0,0,"2020",None,None),202008))
        self.assertTrue(annual_window((0,0,"2020","202007",None),202008))

    def test_radius_tie_and_site_count(self):
        a=np.array([[0.,0.,0.],[200.,0.,0.],[200.01,0.,0.]])
        b=np.array([[0.,0.,0.]])
        hits,total=intersects(a,b)
        np.testing.assert_array_equal(hits,[True,True,False])
        self.assertEqual(total,1)
        hits,total=intersects(a,np.empty((0,3)))
        np.testing.assert_array_equal(hits,[False,False,False])
        self.assertEqual(total,0)


if __name__=="__main__":
    unittest.main()
