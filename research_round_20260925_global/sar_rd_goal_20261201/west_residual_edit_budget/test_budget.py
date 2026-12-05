import itertools
import unittest

import numpy as np
from scipy.sparse import csr_matrix
from study import Chamber


class EditBudgetTest(unittest.TestCase):
    def test_ties_and_forced_duplicate(self):
        s=np.array([3., 2., 1., 2., .5])
        g=csr_matrix([[1,0],[1,0],[0,1],[0,0],[0,0]],dtype=bool)
        q=Chamber(s,g,np.array(['ship','ship','ship','explicit_nonship','unmatched']),
                  np.array([False,False,True,True,True]))
        x=q.at(2.,1.,1.,2,2)
        self.assertEqual(x["forced_repeated_ship_alerts"],1)
        self.assertEqual(x["forced_extra"],1)
        self.assertEqual(x["minimum_new_alerts"],1)
        self.assertEqual(x["minimum_old_alerts_removed"],0)
        self.assertFalse(q.at(2.,0.,1.,2,1)["feasible"])
        self.assertFalse(q.at(np.nextafter(2.,np.inf),1.,1.,2,0)["feasible"])

    def test_edit_counts_against_exhaustive_subsets(self):
        base=np.array([3.,2.,2.,1.,0.])
        g=csr_matrix([[1,0],[1,1],[0,0],[0,1],[0,0]],dtype=bool)
        roles=np.array(['ship','ship','explicit_nonship','ship','unmatched'])
        allowed=np.array([False,True,True,True,False])
        q=Chamber(base,g,roles,allowed)
        for t,minus,plus,b,target in itertools.product((1.,2.,2.5),(0.,1.),(0.,1.),(0,1,2),(1,2)):
            result=q.at(t,minus,plus,target,b)
            must=base-minus*allowed>=t
            may=base+plus*allowed>=t
            feasible=[]
            for choice in itertools.product((False,True),repeat=len(base)):
                a=np.array(choice)
                if np.any(must & ~a) or np.any(a & ~may):
                    continue
                h=q.rank(a[q.ship_idx])
                if h>=target and a.sum()-h<=b:
                    feasible.append((np.count_nonzero(a & (base<t)),np.count_nonzero(~a & (base>=t))))
            self.assertEqual(result["feasible"],bool(feasible))
            if feasible:
                self.assertIn((result["minimum_new_alerts"],result["minimum_old_alerts_removed"]),feasible)

if __name__=="__main__":
    unittest.main()
