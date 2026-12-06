import unittest

import numpy as np

from triad import triangle


class TestTriangle(unittest.TestCase):
    def test_pairwise_match_only_counts_if_it_uses_same_alarm(self):
        locations = np.array([[4000000., 7000000.], [4000020., 7000000.]])
        # The photo and same AIS target are spatially near both alarms.
        # Follow the known aperture rather than report a transitive match.
        found = triangle(locations[:1], locations[:1], locations, [[False, True]])
        self.assertEqual(found[200]["paired_view_linked_to_both"], 1)
        self.assertEqual(found[200]["all_same_triplet"], 0)
        aligned = triangle(locations[:1], locations[:1], locations, [[True, False]])
        self.assertEqual(aligned[200]["all_same_triplet"], 1)


if __name__ == "__main__":
    unittest.main()
