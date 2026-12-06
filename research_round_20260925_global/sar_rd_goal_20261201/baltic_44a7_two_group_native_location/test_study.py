import unittest

from study import move_labels


class TestFixedAlarm(unittest.TestCase):
    def test_only_coordinates_change_in_every_hypothesis(self):
        calls = [(7., 1, 11, 3, 4, 9., 2.), (1., 4, 11, 3, 4, 9., 2.)]
        by_group = {
            1: [(11, {"native_rectangle_midpoint": (1., 2.), "original_clock/0.0": (3., 4.)})],
            4: [(11, {"native_rectangle_midpoint": (6., 7.), "original_clock/0.0": (8., 9.)})],
        }
        result = move_labels(calls, by_group, lambda a, b: (a + 10., b + 20.))
        self.assertEqual(result["separate"], calls)
        self.assertEqual(result["native_rectangle_midpoint"],
                         [calls[0][:5] + (11., 22.), calls[1][:5] + (16., 27.)])
        self.assertEqual(result["original_clock/0.0"][1][:5], calls[1][:5])

    def test_window_disagreement_fails(self):
        with self.assertRaises(ValueError):
            move_labels([(7., 1, 11, 3, 4, 9., 2.)],
                        {1: [(10, {"native_rectangle_midpoint": (1., 2.)})]}, lambda x, y: (x, y))


if __name__ == "__main__":
    unittest.main()
