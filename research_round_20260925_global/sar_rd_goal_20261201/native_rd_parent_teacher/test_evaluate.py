"""Test threshold choice, tie behavior, fit-lock validation, and grouped metrics."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import evaluate


class Thresholds(unittest.TestCase):
    def test_threshold_includes_equal_scores_as_one_group(self):
        labels = np.array([1, 0, 1, 1, 0])
        score = np.array([4.0, 3.0, 3.0, 1.0, 0.0])
        cut, values = evaluate.best_at_recall(labels, score, required=2)
        self.assertEqual(cut, 1.0)
        self.assertEqual((values["tp"], values["fp"]), (3, 1))
        cut, values = evaluate.best_at_recall(labels[:3], score[:3], required=2)
        self.assertEqual(cut, 3.0)
        self.assertEqual((values["tp"], values["fp"]), (2, 1))

    def test_same_acquisition_wave_pairs_avoid_cross_group_ordering(self):
        label = np.array([1, 0, 1, 0, 0, 1])
        score = np.array([4.0, 3.0, 1.0, 2.0, 5.0, 5.0])
        day = np.array(["A", "A", "B", "B", "B", "B"])
        iw = np.array([1, 1, 1, 1, 2, 2])
        value = evaluate.within_acquisition_wave(label, score, day, iw)
        self.assertEqual(value["pairs"], 3)
        self.assertAlmostEqual(value["pair_auc"], 0.5)
        self.assertAlmostEqual(value["equal_acquisition_auc"], 0.625)

    def test_lock_rejects_a_nonfit_parent_even_with_fit_counts(self):
        with TemporaryDirectory() as t:
            p = Path(t)
            y = np.r_[np.ones(93, dtype=np.int32), np.zeros(44, dtype=np.int32)]
            days = np.resize(np.array(sorted(evaluate.FIT)), len(y))
            days[0] = "20200719"
            oof = p / "oof.npz"
            np.savez(oof, y=y, day=days, iw=np.ones_like(y), method_names=evaluate.ARMS,
                     seeds=evaluate.SEEDS, logits=np.ones((8, 3, len(y))))
            lock = p / "threshold_lock.json"
            with self.assertRaises(AssertionError):
                evaluate.freeze(oof, lock)
            self.assertFalse(lock.exists())

    def test_false_positive_upper_bound_at_zero(self):
        value = evaluate.point(np.array([1] * 4 + [0] * 3), np.array([1] * 4 + [0] * 3), 0.5)
        self.assertAlmostEqual(value["fpr_one_sided_upper"], 1 - 0.05 ** (1 / 3))
        self.assertEqual(value["precision"], 1.0)


if __name__ == "__main__":
    unittest.main()
