import unittest
import numpy as np
from study import lateral_axis, public_offset

class RigidityTests(unittest.TestCase):
    def test_offset_uses_heading_and_starboard(self):
        np.testing.assert_allclose(lateral_axis(0, -80, 1.5), [1.5,-80.])
        np.testing.assert_allclose(lateral_axis(90, 100, 2), [100.,-2.],atol=1.e-12)
        np.testing.assert_allclose(lateral_axis(321, -80, 1.5),[51.51140301,-61.22792296],atol=.003)

    def test_same_control_distance_on_wgs84(self):
        from pyproj import Geod
        geod=Geod(ellps="WGS84")
        ref=(24.9,64.9)
        p=public_offset(geod, ref, np.array([40.,0]))
        az,_,m=geod.inv(*ref,*p)
        self.assertAlmostEqual(az,90.)
        self.assertAlmostEqual(m,40.)

