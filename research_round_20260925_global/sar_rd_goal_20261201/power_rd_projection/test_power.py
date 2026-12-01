"""Synthetic checks for the input boundary, circular Doppler convention and broadband control."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from project_power import check_input, project


class PowerTests(unittest.TestCase):
    def test_rejects_phase_and_incomplete_observations(self):
        centers = np.arange(0, 64, 16)
        power = np.zeros((4, 64, 512), np.float32)
        check_input(power, centers, 64)
        with self.assertRaises(ValueError):
            check_input(power.astype(np.complex64), centers, 64)
        with self.assertRaises(ValueError):
            check_input(power[:3], centers[:3], 64)
        power[1, 2, 3] = -1
        with self.assertRaises(ValueError):
            check_input(power, centers, 64)

    def test_known_folded_ridge_and_wideband_average(self):
        count = 128
        centers = np.arange(0, count, 16)
        prf, rate, first, line_time = 100., -400., .143, .0025
        geom = SimpleNamespace(burst_row=0, line_interval=line_time, aperture=140.,
                               pulse=lambda row: np.zeros_like(row) + 64.)
        mock = (geom, prf, 10., .8, np.full(512, rate), first)
        index = 198
        expected = rate * (first + (centers - .5) / prf - index * line_time)
        self.assertTrue(np.any(np.abs(expected) > prf / 2))
        bin_center = np.remainder(32 + 64 * expected / prf, 64)
        difference = (np.arange(64)[None, :] - bin_center[:, None] + 32) % 64 - 32
        trace = np.exp(-.5 * (difference / .6) ** 2)
        power = np.broadcast_to(trace[:, :, None], (len(centers), 64, 512)).astype(np.float32)
        with patch("project_power.sensor_parameters", return_value=mock):
            ridge = project(power, centers, count, None, None, 1, False, "single", "cpu")
            broad = project(power, centers, count, None, None, 1, False, "all", "cpu")
        local_max = 175 + int(np.argmax(ridge[175:221, 255]))
        self.assertEqual(local_max, index)
        self.assertGreater(ridge[index, 255], 4 * broad[index, 255])
        self.assertTrue(np.allclose(broad[175:221, 255], broad[index, 255]))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
