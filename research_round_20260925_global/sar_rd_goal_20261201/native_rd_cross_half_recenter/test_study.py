import unittest
import numpy as np

from study import methods, OFFSETS


class CrossValidationTest(unittest.TestCase):
    def test_cross_scores_opposite_half(self):
        first = [0, 2, 1, 0, 0, 6, 0]
        second = [0, 5, 0, 0, 0, 2, 0]
        result, shifts = methods(np.array([first,second]))
        self.assertEqual(shifts, (int(OFFSETS[5]),int(OFFSETS[1])))
        self.assertEqual(result["fixed"],0)
        self.assertEqual(result["self_max"],5)
        self.assertEqual(result["cross"],2)
        self.assertEqual(result["reflected"],5)
        self.assertEqual(result["shared_peak"],2)

    def test_ties_prefer_unmoved_center(self):
        _, shifts = methods(np.ones((2,7)))
        self.assertEqual(shifts,(0,0))


if __name__=="__main__":
    unittest.main()
