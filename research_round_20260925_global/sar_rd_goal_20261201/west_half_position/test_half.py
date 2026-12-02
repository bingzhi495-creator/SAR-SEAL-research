import unittest
import numpy as np
from half_maps import halves,POSITIONS,INDEX,TURN,OPPOSITE,transfer


class HalfWindowTests(unittest.TestCase):
    def test_earlier_change_has_no_later_effect(self):
        x=np.ones((2,256),complex)
        y=np.zeros((2,256))
        a=halves(x,y)
        x[:,:128]*=2.
        b=halves(x,y)
        np.testing.assert_array_equal(a[:,2:],b[:,2:])
        np.testing.assert_allclose(b[:,:2],4*a[:,:2])

    def test_rotation_preserves_radius_but_can_miss_true_held_out_peak(self):
        a=np.zeros((1,len(POSITIONS)))
        b=a.copy()
        a[0,INDEX[(0,2)]]=10.
        b[0,INDEX[(0,2)]]=8.
        now,*_=transfer(a,b)
        wrong,*_=transfer(a,b,TURN)
        self.assertGreater(now[0,0],wrong[0,0])
        self.assertEqual(now[0,1],0.)
        self.assertEqual(wrong[0,1],-9.)
        np.testing.assert_array_equal(POSITIONS[OPPOSITE],-POSITIONS)


if __name__=="__main__":
    unittest.main()
