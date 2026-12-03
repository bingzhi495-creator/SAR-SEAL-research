"""Check the exact project normalization and truthful signal admission."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
from scipy.fft import fft, fftshift

from vh_reader import rd_window, select_positions


def teacher():
    path = Path(__file__).resolve().parents[1] / "native_rd_parent_teacher/materialize.py"
    spec = importlib.util.spec_from_file_location("teacher_crop_reference", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Tests(unittest.TestCase):
    def test_exact_teacher_transform_128(self):
        rng = np.random.default_rng(15)
        x = (rng.standard_normal((128,33)) + 1j*rng.standard_normal((128,33))).astype(np.complex64)
        module = teacher()
        original = np.abs(fftshift(fft(x.astype(np.complex128)*module.HANN, axis=0, norm="ortho"), axes=0)) ** 2
        actual, valid = rd_window(x[None])
        self.assertTrue(valid[0])
        np.testing.assert_array_equal(actual[0], module.relative_db(original))

    def test_dc_center_and_nonfinite_or_empty(self):
        x = np.ones((4,64,17), np.complex64)
        x[1, 7, 0] = np.nan
        x[2] = 0
        x[2, 0, 1] = 3
        x[3] *= 3
        power, valid = rd_window(x)
        np.testing.assert_array_equal(valid, [True, False, False, True])
        np.testing.assert_array_equal(power[0], power[3])
        self.assertTrue(np.isnan(power[1:3]).all())
        self.assertEqual(np.argmax(power[0,:,0]), 32)

    def test_subset_preserves_caller_order(self):
        p = [[1, 2], [3, 4], [5, 6]]
        np.testing.assert_array_equal(select_positions(p, [2, 0, 2]), [[5, 6], [1, 2], [5, 6]])


if __name__ == "__main__":
    unittest.main()
