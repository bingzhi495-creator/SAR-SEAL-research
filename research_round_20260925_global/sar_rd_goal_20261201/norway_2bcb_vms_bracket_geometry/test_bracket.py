"""Clock brackets and direction checks on known WGS84 test coordinates."""
from datetime import datetime, timedelta, timezone
import unittest

from vms_bracket import Fix, bracket, compare, VMS_KNOT_SCALE


class BracketTest(unittest.TestCase):
    middle = datetime(2019, 6, 10, 5, 29, tzinfo=timezone.utc)

    def make(self, offset, longitude, speed=0., heading=90.):
        return Fix(self.middle + timedelta(seconds=offset), (longitude, 0.), speed, heading)

    def test_brackets_require_a_real_report_on_both_sides(self):
        a, b = self.make(-100, 0), self.make(100, .005)
        self.assertIsNone(bracket([b], self.middle))
        self.assertEqual(bracket([b, a], self.middle), (a, b))

    def test_straight_velocity_models_meet_at_the_center(self):
        speed_deciknots = 1113.1949079 / 200 / VMS_KNOT_SCALE
        a, b = self.make(-100, 0, speed_deciknots), self.make(100, .01, speed_deciknots)
        output = compare(a, b, self.middle)
        self.assertLess(output["maximum_pairwise_model_separation_m"], .01)
        self.assertGreater(output["model_25kt"]["safe_outside_radius_m"], 800)
        self.assertFalse(output["model_5kt"]["compatible"])


if __name__ == "__main__":
    unittest.main()
