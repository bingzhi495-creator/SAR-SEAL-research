import unittest
import numpy as np
from confirm_native import fitted, corrected


class LocalScoreTests(unittest.TestCase):
    def test_training_learns_only_positive_weight(self):
        first=np.zeros(6)
        positive=np.array([False, False, False, True, True, True])
        fit=fitted(first, np.arange(6.), positive)
        inverted=fitted(first, -np.arange(6.), positive)
        self.assertGreater(fit["gain"], 0)
        self.assertEqual(inverted["gain"], 0.)
        self.assertLessEqual(fit["gain"], 1.5)

    def test_unmeasured_scores_and_unaltered_locations(self):
        calls=np.array([[.3,1,2], [.2,3,4], [.1,5,6]])
        vals=np.array([-10.,np.nan,10.])
        model={"center":0., "scale":1., "gain":1.}
        scored=corrected(calls, vals, np.array([True,False,True]), model)
        middle=scored[scored[:,1]==3]
        np.testing.assert_array_equal(middle,calls[1:2])
        np.testing.assert_array_equal(scored[:,1:],calls[::-1,1:])


if __name__ == "__main__":
    unittest.main()
