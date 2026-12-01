import unittest
import numpy as np
from dedup import Call,select


class ModelNMS(unittest.TestCase):
    def test_requires_same_chart_short_distance_and_overlap(self):
        def call(s,dx,k,box,i):return Call(s,np.array([dx,0.,0.]),k,box,i)
        a=call(.9,0,'a',[0,0,10,10],0);dup=call(.8,20,'a',[1,1,11,11],1)
        disjoint=call(.7,32,'a',[22,2,32,12],2);other=call(.6,21,'b',[1,1,11,11],3)
        self.assertEqual([r.index for r in select([other,disjoint,dup,a],50,True)],[0,2,3])
        self.assertEqual(len(select([a,dup,disjoint,other],0,False)),4)


if __name__=='__main__':unittest.main()
