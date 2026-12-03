"""Verify that a requested duration reaches the actual full-batch optimizer."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch


sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "west_pulse_mamba"))
import pulse_model


class DurationTest(unittest.TestCase):
    def test_requested_epochs_set_updates_and_change_saved_model(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(7)
        rows = np.array([[2, 0, 0], [1, 1, 1], [2, 2, 2], [2, 3, 3]], dtype="f4")
        batch = rng.normal(size=(4, 32, 6)).astype("f4")
        roles = np.array([1, 0, 0, 2])
        with TemporaryDirectory() as scratch:
            data = Path(scratch)
            snapshots = []
            with patch.object(pulse_model, "load_labeled_rows", return_value=(rows, batch, roles, {})):
                with patch.object(pulse_model.model, "SEEDS", (71,)):
                    for updates in (2, 4):
                        folder = data / str(updates)
                        folder.mkdir()
                        with patch.object(pulse_model.model.prior, "HERE", folder):
                            pulse_model.fit(data, 0., folder, ("conv",), updates=updates)
                        receipt = json.loads((folder / "training.json").read_text(encoding="utf8"))
                        self.assertEqual(receipt["updates"], updates)
                        weights = torch.load(folder / "weights.pt", weights_only=True)["conv_71"]
                        snapshots.append(weights["out.bias"])
            self.assertFalse(torch.equal(*snapshots))


if __name__ == "__main__":
    unittest.main()
