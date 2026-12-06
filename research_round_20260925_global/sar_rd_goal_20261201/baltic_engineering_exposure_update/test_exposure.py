from math import log
from unittest import TestCase, main

from exposure import exposure_required, union_bounds


class AccountingTest(TestCase):
    def test_original_zero_rule_and_one_extra(self):
        self.assertAlmostEqual(exposure_required(0), -1000*log(.05))
        self.assertAlmostEqual(exposure_required(1), 4743.864518390577)
        self.assertEqual(union_bounds(206.875, 412.625, 80.5), (539., 619.5))
        self.assertEqual(union_bounds(1., 5., 3.), (5., 6.))


if __name__ == "__main__":
    main()
