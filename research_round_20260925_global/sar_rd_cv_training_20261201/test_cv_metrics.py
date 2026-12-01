import unittest

from cv_metrics import match_predictions, operating_point


class DetectorMetricsTest(unittest.TestCase):
    def test_duplicate_detection_cannot_match_same_ship_twice(self):
        gt = {1: [[1, 1, 10, 10]], 2: [[20, 20, 30, 30]], 3: []}
        preds = [
            (1, 0.9, [1, 1, 10, 10]),
            (1, 0.8, [1, 1, 10, 10]),
            (3, 0.7, [1, 1, 10, 10]),
            (2, 0.6, [20, 20, 30, 30]),
        ]
        matches = match_predictions(gt, preds)
        self.assertEqual([is_tp for _, is_tp in matches], [True, False, False, True])
        result = operating_point(matches, 2, min_recall=0.8)
        self.assertEqual((result["threshold"], result["tp"], result["fp"]), (0.6, 2, 2))

    def test_tied_scores_are_atomic_at_operating_point(self):
        result = operating_point([(0.9, True), (0.9, False), (0.5, True)], 2, min_recall=0.5)
        self.assertEqual((result["threshold"], result["tp"], result["fp"]), (0.9, 1, 1))


if __name__ == "__main__":
    unittest.main()
