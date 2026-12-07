"""Check public station coordinate selection and control-window coverage tests."""
import unittest

from local_love import coordinates, covers


class GeometryTest(unittest.TestCase):
    def test_reads_one_point_from_degenerate_official_bounds(self):
        self.assertEqual(coordinates(b'<div class="Southernmost_Latitude">68.9079</div>'
            b'<div class="Northernmost_Latitude">68.9079</div>'
            b'<div class="Westernmost_Longitude">14.38575</div>'
            b'<div class="Easternmost_Longitude">14.38575</div>'), (14.38575, 68.9079))

    def test_no_claim_outside_compressed_window(self):
        self.assertTrue(covers([90, 110], 0, 400, 150, 80))
        self.assertFalse(covers([79, 110], 0, 400, 150, 80))
        self.assertFalse(covers([90, 180], 0, 400, 150, 80))


if __name__ == "__main__":
    unittest.main()
