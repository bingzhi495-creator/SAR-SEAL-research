import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "west_rd_cutoff_training_300"))
from train_cutoff import ARMS, fit_students


class TrainingLengthTest(unittest.TestCase):
    def test_uses_requested_exposure_and_reaches_same_final_learning_rate(self):
        torch.set_num_threads(1)
        x = np.linspace(-1, 1, 36 * 19, dtype=np.float32).reshape(36, 19)
        margin = np.linspace(0, 2, 36, dtype=np.float32)
        labels = np.arange(36) % 2 == 0

        for rounds, updates in ((2, 3), (4, 6)):
            with self.subTest(rounds=rounds):
                models, receipt = fit_students(x, margin, labels, exposure_rounds=rounds)
                self.assertEqual(set(models), set(ARMS))
                self.assertEqual(receipt["updates"], updates)
                self.assertEqual(receipt["equivalent_exposures"], rounds)
                self.assertAlmostEqual(receipt["final_lr"], 0.000005)
