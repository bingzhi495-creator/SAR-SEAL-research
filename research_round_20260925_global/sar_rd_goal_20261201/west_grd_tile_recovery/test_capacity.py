"""Analytic tests for the support capacity evaluator."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from capacity import DailyScene, EDGE_VARIANTS, _coverage, compare_capacity, read_edge


def few_candidates(known_history=False):
    scores = np.array([-2., 2., 1., -1., -1.5, -2.5])
    neighbors = [([0], "unmatched"), ([], "explicit_nonship"), ([], "unmatched"),
                 ([], "ignored"), ([0], "unmatched"), ([1], "unmatched")]
    history = np.array([False, known_history, False, False, False, False])
    support = {
        "prior": np.zeros(len(scores), bool),
        "guard3": np.zeros(len(scores), bool),
        "guard1": np.array([False, True, False, False, False, False]),
        "halo": np.array([False, True, True, False, False, False]),
    }
    return DailyScene(scores, neighbors, 2, history, support)


class CapacityTest(unittest.TestCase):
    def test_support_and_caps_have_distinct_exact_alarm_floors(self):
        days = {"one": few_candidates()}
        data = compare_capacity(days, target=2, budget=0, cutoffs={"raw": -2.5})
        for name, count in (("prior", 3), ("guard3", 3), ("guard1", 2), ("halo", 1)):
            self.assertEqual(data[f"history_and_{name}_unlimited"]["at_recall80"]["extra"], count)
            self.assertEqual(data[f"history_and_{name}_max2"]["at_recall80"]["extra"], 3)
        point = data["history_and_halo_unlimited"]["at_recall80"]
        self.assertEqual(point["ships"], 2)
        self.assertEqual(point["breakdown"], dict(explicit_nonship=0, unmatched=0, ignored=1, duplicate=1))
        self.assertEqual(point["threshold"], -2.5)

    def test_history_uncapped_and_coverage_references_guard_if_prior_unavailable(self):
        row = few_candidates(known_history=True)
        ready = {key: row.ready[key] for key in EDGE_VARIANTS}
        row = DailyScene(row.scores, row.neighbors, row.reference_count, row.history, ready)
        data = compare_capacity({"one": row}, target=2, budget=0, cutoffs={"raw": -2.5})
        self.assertNotIn("history_and_prior_max2", data)
        self.assertEqual(data["history_and_halo_max2"]["at_recall80"]["extra"], 2)
        coverage = _coverage(row, [(2., "explicit_nonship", None, 1), (1., "unmatched", None, 2)])
        self.assertEqual(coverage["coverage_comparator"], "guard3")
        self.assertEqual(coverage["variants"]["halo"]["new_at_original_high_by_role"]["unmatched"], 1)

    def test_broad_missing_only_diagnostic_can_raise_below_read_floor(self):
        scores = np.array([2., -3.2, -3.3])
        history = np.zeros(3, bool)
        supports = {name: np.array([True, True, False]) for name in EDGE_VARIANTS}
        row = DailyScene(scores, [([], "unmatched"), ([0], "unmatched"), ([1], "unmatched")],
                         2, history, supports)
        data = compare_capacity({"one": row}, target=1, budget=0, cutoffs={"raw": -2.375}, diagnostic=True)
        checked = data["diagnostic_free_reorder_missing_checked_only"]["at_original_high"]
        broad = data["diagnostic_free_reorder_missing_including_below_read_floor"]["at_original_high"]
        self.assertEqual(checked["ships"], 0)
        self.assertEqual(broad["ships"], 1)
        self.assertEqual(broad["mandatory_roles"]["unmatched"], 1)

    def test_edge_receipt_enforces_inclusive_read_floor_and_fixed_proposals(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            calls = np.array([[-3.2, 0, 0], [-3.21, 0, 1]])
            fields = {"full_calls": calls}
            for key in EDGE_VARIANTS:
                fields[f"full_{key}_ready"] = np.array([True, False])
                fields[f"full_{key}_peak"] = np.array([12., np.nan])
            target = folder / "dev_edge.npz"
            np.savez(target, **fields)
            np.testing.assert_array_equal(read_edge(folder, "dev", "full", calls)["halo"], [True, False])
            with self.assertRaises(AssertionError):
                read_edge(folder, "dev", "full", calls[::-1])
            fields["full_halo_ready"][1] = True
            fields["full_halo_peak"][1] = 12.
            np.savez(target, **fields)
            with self.assertRaises(AssertionError):
                read_edge(folder, "dev", "full", calls)


if __name__ == "__main__":
    unittest.main()
