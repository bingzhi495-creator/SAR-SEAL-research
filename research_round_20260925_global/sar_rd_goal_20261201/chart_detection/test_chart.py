import unittest
import numpy as np
from chart_fit import target_maps, summarize_events
from chart_geometry import align_record


class DenseTargetTest(unittest.TestCase):
    def test_roles_heatmap_and_duplicate_target_denominator(self):
        record={"native_shape":[640,512],"valid_grid":np.ones((40,128),bool),"objects":[
            {"center":[161,100],"box":[130,194,98,102],"confidence":"MEDIUM","is_vessel":True},
            {"center":[422,419],"box":[400,450,400,440],"confidence":"HIGH","is_vessel":False},
            {"center":[12,5],"box":[0,30,0,10],"confidence":"HIGH","is_vessel":None}]}
        y, w = target_maps(record,40)
        self.assertEqual(np.count_nonzero(y==1),1)
        self.assertEqual(w[0,0],0)
        self.assertEqual(w[26,104],3)
        ident=("scene","A","within_2km")
        rows=[(2.0,"hit",ident),(1.5,"hit",ident),(.7,"unadjudicated",None)]
        res=summarize_events(rows,{ident,("s","missing","missing")})
        self.assertEqual(res["at_max32"]["unique_recall"],.5)
        self.assertIsNone(res["first_at_80_recall"])

    def test_clipping_separates_censored_support_and_unobserved_center(self):
        r={"native_shape":[240,512],"objects":[{"box":[10,100,10,20]}, {"box":[0,15,10,20]}]}
        g={"delta":-32,"height_untruncated_lower_edge":240,"centers":[[20,15,True],[-23,15,False]]}
        align_record(r,g)
        self.assertEqual(r['objects'][0]['box'],[0,68,10,20])
        self.assertEqual(r['objects'][0]['box_status'],'censored')
        self.assertIsNone(r['objects'][1]['center'])
        self.assertIsNone(r['objects'][1]['box'])


if __name__=="__main__":
    unittest.main()
