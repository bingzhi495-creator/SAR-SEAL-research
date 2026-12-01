import unittest

from full_scan import annotate_proposals, curve


class FullScanSemantics(unittest.TestCase):
    def test_nonship_overlap_with_unknown_is_ambiguous_and_known_identity_counted_once(self):
        pos = ("s", "P", "outside_2km")
        nonship = ("s", "N", "outside_2km_censored_above_10km")
        objs = [([0,10,0,10],"positive",pos), ([20,80,20,80],"nonship",nonship),
                ([40,70,40,70],"uncertain",("s","uncertain","missing"))]
        calls = [(1.,0,0),(.9,10,10),(.8,30,30),(.7,31,31),(.6,50,50),(.5,120,120)]
        labeled = annotate_proposals(calls,objs)
        self.assertEqual([v[1] for v in labeled],["hit","duplicate","known_nonship","known_nonship","ambiguous","unadjudicated"])
        result = curve(labeled,1)["at_full_candidate_budget"]
        self.assertEqual(result["unique_source_nonship_ids"],1)
        self.assertEqual(result["unique_source_nonships_by_shore"],{nonship[2]:1})
        self.assertEqual(result["unique_publisher_centers_hit"],1)


if __name__ == "__main__":
    unittest.main()
