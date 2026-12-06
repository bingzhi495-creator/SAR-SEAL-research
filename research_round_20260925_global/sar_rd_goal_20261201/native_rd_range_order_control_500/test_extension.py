"""Check 500-round propagation under a spawned Windows-style worker, without training."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from unittest.mock import patch
import unittest

import numpy as np

import extension


def probe_fold(rounds):
    days = np.asarray(["A"] * 31 + ["B"] * 106)
    roles = np.tile([0, 1], 53)
    study = extension.study
    plan = study.training_budget

    def planned_fit(path, total, day_rows, fit_ids, query_ids, budget):
        return {}, plan(len(fit_ids), budget)

    with patch.object(study, "fit_predict", planned_fit):
        _, _, _, receipt = study.by_date(None, len(days), days, "A", rounds)
    short = study.length.shared_batches(roles, 11, plan(len(roles), 300)["updates_per_seed_per_arm"])
    long = study.length.shared_batches(roles, 11, receipt["updates_per_seed_per_arm"])
    return receipt, len(long), bool(np.array_equal(short, long[:len(short)])), study.length.STEPS


class ExtensionTest(unittest.TestCase):
    def test_long_budget_crosses_spawn_boundary_without_changing_batch_prefix(self):
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:
            receipt, updates, same_prefix, teacher_updates = worker.submit(probe_fold, extension.ROUNDS).result()
        self.assertEqual(receipt, dict(fit_count=106, updates_per_seed_per_arm=2209,
                                       slots_per_seed_per_arm=53016))
        self.assertEqual(updates, 2209)
        self.assertTrue(same_prefix)
        self.assertEqual(teacher_updates, 180)
        self.assertEqual(extension.study.training_budget(137, 300)["updates_per_seed_per_arm"], 1713)
        self.assertEqual(extension.study.training_budget(137, 500)["updates_per_seed_per_arm"], 2855)


if __name__ == "__main__":
    unittest.main()
