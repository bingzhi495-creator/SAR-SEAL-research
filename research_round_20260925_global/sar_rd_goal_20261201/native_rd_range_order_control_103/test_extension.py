"""Verify the 103-round exposure and batch prefix through Windows-style spawn."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from unittest.mock import patch
import unittest

import numpy as np

import extension


def probe_fold():
    study = extension.study
    days = np.asarray(["A"] * 31 + ["B"] * 106)
    roles = np.tile([0, 1], 53)

    def planned_fit(path, total, day_rows, fit_ids, query_ids, budget):
        return {}, study.training_budget(len(fit_ids), budget)

    with patch.object(study, "fit_predict", planned_fit):
        _, _, _, receipt = study.by_date(None, len(days), days, "A", extension.ROUNDS)
    earlier = study.length.shared_batches(roles, 11, receipt["updates_per_seed_per_arm"])
    later_updates = study.training_budget(len(roles), 300)["updates_per_seed_per_arm"]
    later = study.length.shared_batches(roles, 11, later_updates)
    return receipt, bool(np.array_equal(earlier, later[:len(earlier)]))


class ExtensionTest(unittest.TestCase):
    def test_budget_and_batch_prefix_cross_spawn(self):
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"),
                                 initializer=extension.configure_worker) as pool:
            receipt, same_prefix = pool.submit(probe_fold).result()
        self.assertEqual(receipt, dict(fit_count=106, updates_per_seed_per_arm=455,
                                       slots_per_seed_per_arm=10920))
        self.assertTrue(same_prefix)

    def test_full_budget_and_prior_compatibility(self):
        self.assertEqual(extension.training_budget(137, extension.ROUNDS),
                         dict(fit_count=137, updates_per_seed_per_arm=588, slots_per_seed_per_arm=14112))
        self.assertEqual(extension.training_budget(137, 300)["updates_per_seed_per_arm"], 1713)
        self.assertEqual(extension.training_budget(137, 500)["updates_per_seed_per_arm"], 2855)


if __name__ == "__main__":
    unittest.main()
