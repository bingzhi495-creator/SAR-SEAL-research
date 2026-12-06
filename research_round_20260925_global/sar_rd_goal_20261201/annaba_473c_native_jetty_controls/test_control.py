import unittest
import numpy as np
from study import contrast

class ContrastTests(unittest.TestCase):
    def test_target_compared_with_controls_of_equal_support(self):
        current = np.array([[10., 100., *([10.] * 9)],
                            [100., 10., *([100.] * 9)]])
        result = contrast(current)
        self.assertEqual(result["target_minus_water_median_dB"], [[0.,10.],[0.,-10.]])
        self.assertEqual(result["target_beats_water_max"], [0,1])

if __name__ == "__main__":
    unittest.main()
