import unittest
import torch

from schedule import fit_checkpoints


class CheckpointsTest(unittest.TestCase):
    def test_shared_trajectory_records_values_at_requested_updates(self):
        model = torch.nn.Linear(1, 1, bias=False)
        model.weight.data.fill_(2.)
        optimizer = torch.optim.SGD(model.parameters(), lr=.125)
        saved, history = fit_checkpoints(model, optimizer, lambda: model.weight.square().sum(), (1, 3))
        self.assertEqual(list(saved), [1, 3])
        self.assertEqual(history, [4., 2.25, 1.265625])
        self.assertEqual(float(saved[1].weight.detach().item()), 1.5)
        self.assertEqual(float(saved[3].weight.detach().item()), .84375)
        self.assertEqual(float(model.weight.detach().item()), .84375)


if __name__ == "__main__":
    unittest.main()
