from unittest import TestCase

from study import expected_budget, validate_training


class BudgetTest(TestCase):
    def test_exposure_rounds_and_batching(self):
        budget = expected_budget()
        self.assertEqual(budget["updates"], 717)
        self.assertEqual(budget["sample_slots"], 17_208)
        self.assertAlmostEqual(budget["equivalent_exposures"], 103.0419161677)
        self.assertEqual(budget["parameters"], 337)

    def test_inconsistent_realized_updates_raise(self):
        validate_training(expected_budget())
        with self.assertRaises(ValueError):
            validate_training({**expected_budget(), "updates": 718})
