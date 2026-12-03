"""Checks for reference geometry, held-half selection and global power scaling."""
import numpy as np
from censoring import measurements


def test_reference():
    power = np.ones((2, 2, 9))
    power[0, :, [0,2]] = 32.
    power[1, :, [7,8]] = 32.
    power[0, :, 3:6] = 16.
    template = np.repeat(np.sqrt(power)[:, :, None, :], 32, axis=2).reshape(1,2,64,9)
    signal = measurements(template)
    far_mean = (2*32+4)/6
    expected = np.log10([[16/far_mean,far_mean,far_mean/16.5,far_mean/8.75,far_mean]])
    np.testing.assert_allclose(signal, expected, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(measurements(template[:, :, ::-1]), signal, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(measurements(3j*template), signal, rtol=1e-10, atol=1e-10)
    alternating = template.copy()
    alternating[0,0,32:,:]=1
    alternating[0,0,32:,[7,8]]=np.sqrt(32)
    alternating[0,0,32:,3:6]=4
    assert measurements(alternating)[0,1] < 0


if __name__ == "__main__":
    test_reference()

