import unittest

import numpy as np

from joint_matching import compare_strict_apertures


class JointMatchingTest(unittest.TestCase):
    def test_central_proxy_can_accept_a_point_which_fails_both_outer_looks(self):
        positions = [{"ship": (0, 0)}, {"ship": (-43, 0)}, {"ship": (43, 0)}]
        candidates = np.asarray([[5., 0., 40.]])
        ranks = {name: {"physical": candidates} for name in ("disjoint", "all_three")}
        report = compare_strict_apertures(positions, ranks, (50, 120))

        self.assertLess(np.linalg.norm(candidates[0, 1:]), 50)
        self.assertEqual(report["disjoint"]["matches"]["physical"]["50"], {"top20": 0, "z4": 0})
        self.assertEqual(report["all_three"]["matches"]["physical"]["50"], {"top20": 0, "z4": 0})
        self.assertEqual(report["disjoint"]["matches"]["physical"]["120"], {"top20": 1, "z4": 1})

    def test_outer_pair_uses_shared_identity_even_with_no_central_position(self):
        positions = [{}, {"ship": (5, 0)}, {"ship": (-5, 0), "late_only": (0, 0)}]
        candidates = np.asarray([[5., 0., 0.]])
        ranks = {name: {"physical": candidates} for name in ("disjoint", "all_three")}
        report = compare_strict_apertures(positions, ranks, (50,))

        self.assertEqual(report["disjoint"]["shared_identity_count"], 1)
        self.assertEqual(report["disjoint"]["matches"]["physical"]["50"]["top20"], 1)
        self.assertEqual(report["all_three"]["shared_identity_count"], 0)
        self.assertEqual(report["all_three"]["matches"]["physical"]["50"]["top20"], 0)

    def test_assignment_preserves_maximum_count_and_never_reuses_a_candidate(self):
        locations = {"a": (0, 0), "b": (3, 0)}
        candidates = np.asarray([[5., 1., 0.], [4.5, -1., 0.]])
        ranks = {"disjoint": {"two_peaks": candidates, "one_peak": candidates[:1]},
                 "all_three": {"two_peaks": candidates}}
        report = compare_strict_apertures([locations] * 3, ranks, (2,))
        matches = report["disjoint"]["matches"]

        self.assertEqual(matches["one_peak"]["2"], {"top20": 1, "z4": 1})
        self.assertEqual(matches["two_peaks"]["2"], {"top20": 2, "z4": 2})


if __name__ == "__main__":
    unittest.main()
