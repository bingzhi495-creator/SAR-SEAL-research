import unittest

import numpy as np

from validate_rigidity import dictionary, frequencies, show_case


class RigidityTest(unittest.TestCase):
    def test_known_noise_free_single_and_pair(self):
        for width in (33, 65):
            bands = frequencies(width)
            self.assertEqual(bands[0].sum(), bands[1].sum())
            self.assertFalse(np.any(bands[0] & bands[1]))
            design = dictionary(width, [-5, -3, 0, 3, 5])
            one = show_case(design[2], design[2], design[3:], design[:2][::-1], bands)
            two = show_case(design[2] + .45j * design[3], design[2], design[3:],
                            design[:2][::-1], bands)
            self.assertLess(one[0], 1e-20)
            self.assertLess(two[1], 1e-20)
            self.assertGreater(two[2] - two[1], .01)


if __name__ == "__main__":
    unittest.main()
