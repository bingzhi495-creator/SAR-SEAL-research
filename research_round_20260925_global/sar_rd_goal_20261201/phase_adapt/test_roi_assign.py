import unittest

import torch

from adapt_roi import assign


class ExplicitRoles(unittest.TestCase):
    def test_conflicts_unknowns_and_unmatched(self):
        gt=torch.tensor([[0,0,10,10],[3,0,13,10],[20,0,30,10],[40,0,50,10],[60,0,70,10]],dtype=torch.float32)
        tags=torch.tensor([0,1,2,1,0]); pts=torch.cat([gt,torch.tensor([[80,0,90,10]],dtype=torch.float32)])
        self.assertEqual(assign(pts,gt,tags).tolist(),[-2,-2,-2,1,0,-1])


if __name__=='__main__': unittest.main()
