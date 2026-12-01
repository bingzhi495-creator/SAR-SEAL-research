import unittest
from fit_background import pools


class MatchedNegatives(unittest.TestCase):
    def test_replacement_preserves_per_scene_slots_and_half_shared(self):
        full,sub,weak,record=pools({'a':[1,2,3,4,5],'b':[6,7,8]}, {'a':[11,12,13],'b':[14]}, ['a','b','c'])
        self.assertEqual(full.tolist(),[1,2,3,4,6,7]);self.assertEqual(sub.tolist(),[1,2,6]);self.assertEqual(weak.tolist(),[11,12,14]);self.assertEqual(record['c']['matched_negative_slots'],0)


if __name__=='__main__':unittest.main()
