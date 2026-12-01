import unittest
import numpy as np
from check import compare


def pt(x):return np.array([x,0.,0.])


class Matching(unittest.TestCase):
    def test_greedy_can_lose_real_admissible_pair(self):
        ev=[('ship',pt(0)),('ship',pt(150)),('uncertain',pt(1000))]
        preds=[(.9,pt(50),'a'),(.8,pt(-100),'a'),(.7,pt(1000),'a'),(.6,pt(2000),'a')]
        r=compare(ev,preds,.5)
        self.assertEqual((r['greedy_tp'],r['maximum_tp'],r['minimum_fn']),(1,2,0))
        self.assertEqual((r['ignored'],r['no_reference_within_200m'],r['minimum_benchmark_fp']),(1,1,1))

    def test_cross_chart_suppression_only(self):
        r=compare([('ship',pt(0))],[(.9,pt(0),'a'),(.8,pt(20),'b'),(.7,pt(30),'a')],.7)
        self.assertEqual((r['merged_cross_chart'],r['minimum_duplicates'],r['maximum_tp']),(1,1,1))


if __name__=='__main__':unittest.main()
