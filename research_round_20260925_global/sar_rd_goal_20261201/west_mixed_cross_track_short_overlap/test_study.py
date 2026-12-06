import unittest

from study import ROLES, combine_counts


class RoleTests(unittest.TestCase):
    def test_union_uses_observed_intersection(self):
        zero=dict.fromkeys(ROLES,0)
        a=zero|{"tp":1,"unmatched":4}
        b=zero|{"tp":1,"unmatched":3}
        both=zero|{"unmatched":2}
        self.assertEqual(combine_counts(a,b,both),zero|{"tp":2,"unmatched":5})
        with self.assertRaises(ValueError):
            combine_counts(a,b,zero|{"unmatched":4})


if __name__=="__main__":
    unittest.main()
