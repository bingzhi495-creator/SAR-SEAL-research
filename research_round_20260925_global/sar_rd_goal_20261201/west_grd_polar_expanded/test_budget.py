"""Exact-budget and mask checks with synthetic early training cohorts."""
import unittest

import numpy as np

from budget import july_normalizer, make_plans


class BudgetTest(unittest.TestCase):
    def test_added_and_control_match_date_role_and_weight_exactly(self):
        july = np.array([0, 1, 2, 1, 2, 2])
        may = {"20200514": np.array([2, 2, 1]), "20200511": np.array([1, 2])}
        arms = make_plans(july, may)
        added, control = (arms[k] for k in ("may_add", "july_repeat"))
        roster = np.r_[july, may["20200511"], may["20200514"]]
        np.testing.assert_array_equal(added.indices, np.arange(len(roster)))
        np.testing.assert_array_equal(roster[control.indices], roster)
        self.assertEqual(added.slots, control.slots)
        self.assertEqual(added.slots[-5:], ("20200511",) * 2 + ("20200514",) * 3)
        self.assertTrue((control.indices < len(july)).all())
        np.testing.assert_array_equal(added.identity_weight, control.identity_weight)
        np.testing.assert_array_equal(added.presence_weight, control.presence_weight)
        self.assertTrue((added.presence_weight[len(july):] == 0).all())
        base = arms["july_only"]
        np.testing.assert_array_equal(base.presence_weight, added.presence_weight[:len(july)])
        for arm in arms.values():
            np.testing.assert_allclose(np.bincount(arm.roles, arm.presence_weight), [.2, .4, .4])
            np.testing.assert_allclose(np.bincount(arm.roles, arm.identity_weight), [0., .4, .4])

    def test_overflow_fills_balanced_cycles_and_is_independent_of_date_order(self):
        july = np.array([0, 0, 1, 2, 1, 2, 2])
        may = {"may14": np.repeat([2, 1], [4, 12]), "may11": np.repeat([1, 2], [9, 7])}
        first = make_plans(july, may, seed=9)["july_repeat"]
        second = make_plans(july, dict(reversed(list(may.items()))), seed=9)["july_repeat"]
        np.testing.assert_array_equal(first.indices, second.indices)
        copies = np.bincount(first.indices[len(july):], minlength=len(july))
        for role in (1, 2):
            n = copies[july == role]
            self.assertLessEqual(int(n.max() - n.min()), 1)
        self.assertTrue((copies[july == 0] == 0).all())

    def test_presence_objective_is_invariant_to_unused_may_rows(self):
        july = np.array([0, 1, 2])
        may = {"may11": np.array([1, 2, 2])}
        x = np.array([0., 2., 1., 1.e3, -5.e3, 8.e3])
        result = {}
        for name, plan in make_plans(july, may).items():
            z = x[plan.indices]
            loss = np.logaddexp(0., z) - (plan.roles > 0) * z
            result[name] = plan.presence_weight @ loss
        self.assertEqual(result["july_only"], result["may_add"])
        self.assertEqual(result["july_only"], result["july_repeat"])

    def test_missing_july_role_and_may_weak_label_are_rejected(self):
        with self.assertRaises(ValueError):
            make_plans([0, 2], {"may11": [1, 2]})
        with self.assertRaises(ValueError):
            make_plans([0, 1, 2], {"may11": [0, 2]})

    def test_july_only_normalization_fixes_constant_slots(self):
        x = np.array([[12., 4.], [12., 8.]])
        mean, scale = july_normalizer(x)
        np.testing.assert_array_equal(mean, [12., 6.])
        np.testing.assert_array_equal(scale, [1., 2.])

    def test_optional_high_score_draw_pool_does_not_change_the_july_base(self):
        july = np.array([0, 1, 2, 1, 2])
        eligible = np.array([True, False, True, True, False])
        result = make_plans(july, {"may11": [1, 2], "may14": [1, 1, 2]},
                            july_repeat_eligible=eligible)
        np.testing.assert_array_equal(result["july_only"].indices, np.arange(len(july)))
        np.testing.assert_array_equal(result["july_repeat"].indices[len(july):], [3, 2, 3, 3, 2])
        with self.assertRaises(ValueError):
            make_plans(july, {"may11": [1, 2]}, july_repeat_eligible=eligible & (july != 2))


if __name__ == "__main__":
    unittest.main()
