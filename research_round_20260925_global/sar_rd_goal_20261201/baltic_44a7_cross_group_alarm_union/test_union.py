from unittest import TestCase, main

from study import support_mask


class JointAreaTest(TestCase):
    def test_overlap_requires_other_group_and_common_support(self):
        obs = [(100.,100.),(400.,100.),(800.,100.),(1200.,500.)]
        in_both = [True, True, False, True]
        alternatives = [(100.,330.),(420.,100.),(1000.,500.)]
        alt_in_both = [True, False, True]
        self.assertEqual(support_mask(obs,in_both,alternatives,alt_in_both,240.).tolist(),
                         [True, False, True, True])
        self.assertEqual(support_mask(obs,in_both,[],[],240.).tolist(), [False, False, True, False])


if __name__=="__main__":
    main()
