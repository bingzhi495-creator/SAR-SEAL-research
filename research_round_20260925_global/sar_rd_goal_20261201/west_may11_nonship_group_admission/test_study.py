"""Small tests of exact independent set construction."""
import unittest

from study import components


class ComponentTest(unittest.TestCase):
    def test_shared_reference_transitively_merges_centres(self):
        grouped = list(components([[0, 1], [2, 3], [1, 2], [4, 5], [5, 6]]))
        canonical = [(set(centres), refs) for centres, refs in grouped]
        self.assertEqual(canonical, [({0, 1, 2}, {0, 1, 2, 3}), ({3, 4}, {4, 5, 6})])
        self.assertTrue(canonical[0][1].isdisjoint(canonical[1][1]))

    def test_empty_input_has_no_groups(self):
        self.assertEqual(list(components([])), [])


if __name__ == "__main__":
    unittest.main()
