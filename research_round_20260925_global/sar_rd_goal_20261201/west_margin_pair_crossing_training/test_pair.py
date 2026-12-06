import unittest

import numpy as np
import torch

from study import joint, pairing


class NearPairTest(unittest.TestCase):
    def test_rejects_large_margin_and_uses_distinct_nonship_ids(self):
        ships=np.array([[0.,0.,0.]])
        neg=np.array([[1.,0.,0.],[2.,0.,0.],[3.,0.,0.],[4.,0.,0.]])
        pieces=pairing(ships,np.array([-.15]),[88],neg,np.array([.15,-.14,-.20,-.22]),[7,7,7,9])
        self.assertEqual(pieces,[(88,1,2.),(88,3,4.)])

    def test_crossing_loss_penalizes_ship_below_and_nonship_above(self):
        yes=torch.tensor([.20])
        no=torch.tensor([-.20])
        self.assertLess(joint(yes,no),joint(no,no))
        self.assertLess(joint(yes,no),joint(yes,yes))
        self.assertLess(joint(yes,no),joint(no,yes))


if __name__=="__main__":
    unittest.main()
