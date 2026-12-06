"""Check paired peak choice and the predicted replica interaction."""
import unittest
from types import SimpleNamespace

import numpy as np

import study


class TimedTripletTests(unittest.TestCase):
    def test_source_only_peak_selection(self):
        power = np.zeros((1, 2, 2, 21))
        geom = np.ones_like(power, dtype=bool)
        replicas = geom.copy()
        replicas[0, 0, 0, 1] = False
        power[0, 0, 0, 1] = 100.
        power[0, 0, 0, 2] = 10.
        power[0, 1, 0, 1] = 200.
        power[0, 1, 0, 5] = 20.
        chosen, slots, both = study.choose_slots(power, geom, replicas)
        np.testing.assert_array_equal(slots[0, :, 0], [2, 5])
        np.testing.assert_array_equal(chosen[0, :, 0], [10., 20.])
        self.assertTrue(both.all())

    def test_replica_constraint_compared_with_true_peak(self):
        detected = np.array([[0., 100, 100.]])
        mother = np.array([[[[120, 100], [80, 100]], [[100, 120], [100, 80]]]])
        def read(centers, offsets, band):
            cells = centers[..., None, :] + offsets
            values = np.zeros(cells.shape[:-1], float)
            for pos, value in { (100,100): 2., (120,100):10., (140,100):5., (100,120):12. }.items():
                values[(cells == pos).all(axis=-1)] = value
            return values, np.ones(values.shape, dtype=bool)
        case = SimpleNamespace(parent_centers=lambda pos, en: mother)
        out, coverage = study.score_triplet(SimpleNamespace(read=read), detected, np.zeros((1, 2)), case)
        np.testing.assert_array_equal(out[0], [5., 0., 8., 10.])
        self.assertEqual(coverage["both_signs"], 1)


if __name__ == "__main__":
    unittest.main()
