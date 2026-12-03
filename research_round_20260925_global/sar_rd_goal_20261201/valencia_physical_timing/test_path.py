"""Check two-leg travel against independent constant-motion solutions."""
import unittest

import numpy as np

from physical_timing import C, two_leg_path


class TravelTest(unittest.TestCase):
    def test_receding_ray_uses_the_transmit_and_receive_positions(self):
        initial_distance = 900000.
        speed = 7000.
        anchors = np.zeros((1, 3))
        clocks = np.array([0., .01, .02])

        def orbit(time):
            distance = initial_distance + speed * np.asarray(time)
            return np.stack((distance, np.zeros_like(distance), np.zeros_like(distance)), axis=-1)

        path, receive = two_leg_path(orbit, anchors, clocks)
        emitted_distance = initial_distance + speed * clocks
        travel = 2. * emitted_distance / (C - speed)
        np.testing.assert_allclose(receive[0] - clocks, travel, atol=1e-14, rtol=0.)
        np.testing.assert_allclose(path[0], C * travel, atol=1e-7, rtol=0.)

    def test_stationary_platform_returns_twice_the_range(self):
        def orbit(time):
            return np.broadcast_to([0., 0., 900000.], np.shape(time) + (3,))

        path, _ = two_leg_path(orbit, np.array([[0., 0., 0.], [0., 0., 1000.]]), np.array([1., 2.]))
        np.testing.assert_allclose(path, [[1800000., 1800000.], [1798000., 1798000.]], atol=1e-7, rtol=0.)


if __name__ == "__main__":
    unittest.main()
