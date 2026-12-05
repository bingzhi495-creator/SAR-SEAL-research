"""Verify fixed existing identities and the optimistic added assignment."""
import unittest

from bound import match_capacity


class AppendBoundTest(unittest.TestCase):
    def test_one_to_one_after_preserving_an_existing_identity(self):
        candidates = [[10, 11], [11, 12], [10]]
        self.assertEqual(match_capacity(candidates, {10, 11, 12}), 3)
        self.assertEqual(match_capacity(candidates, {11, 12}), 2)
        self.assertEqual(match_capacity([[10], [10], []], {10, 11}), 1)


if __name__ == "__main__":
    unittest.main()
