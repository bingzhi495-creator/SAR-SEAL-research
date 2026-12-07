import math
import unittest

from study import W, wet_points


class BerthControlsTest(unittest.TestCase):
    def test_waterward_displacement_and_fixed_controls(self):
        start = (25.38, 65.0)
        mark = dict(position_lonlat_deg=start, water_bearing_deg=90., indicated_quay_axis_deg=0.)
        points = wet_points(mark)
        az, _, metres = W["GEOD"].inv(*start, *points[0])
        self.assertAlmostEqual(az, 90.)
        self.assertAlmostEqual(metres, 35.)
        for point, expected in zip(points[1:],(40,40,40,20)):
            _, _, distance = W["GEOD"].inv(*points[0], *point)
            self.assertTrue(math.isclose(distance, expected, abs_tol=1.e-6))


if __name__ == "__main__":
    unittest.main()
