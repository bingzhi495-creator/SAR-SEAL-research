import unittest
import numpy as np
from agreement import pair_features


class MeasurementAgreement(unittest.TestCase):
    def test_scores_cannot_create_a_match_at_another_location(self):
        a=[[2,2,6,6],[50,50,55,55]]
        b={"boxes":[[2,2,6,6],[20,20,30,30]],"scores":[.4,.98]}
        x=pair_features(a,b)
        np.testing.assert_allclose(x[0],[1,.4,.4,0,0])
        np.testing.assert_array_equal(x[1],np.zeros(5))

    def test_missing_second_polarization_detections(self):
        x=pair_features([[0,0,2,2]],{"boxes":[],"scores":[]})
        np.testing.assert_array_equal(x, np.zeros((1,5)))


if __name__=="__main__":
    unittest.main()
