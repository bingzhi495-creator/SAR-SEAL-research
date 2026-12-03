"""Verify center-excluded spectral support and known-orientation controls."""
import numpy as np

from wave_test import AXIS, SIZE, holdout, spatial_shuffle, spectrum


def checks():
    rng = np.random.default_rng(47)
    rows, cols = AXIS
    carrier = 2*np.pi*(rows*3 + cols*4)/64
    ortho = 2*np.pi*(rows*(-4) + cols*3)/64
    phase = rng.uniform(-np.pi,np.pi,(4,2,1,1))
    values = np.cos(carrier+phase)+.03*rng.standard_normal((4,2,SIZE,SIZE))
    mask = rng.uniform(size=(4,SIZE,SIZE)) >= .08
    correct = spectrum(values, mask)
    assert (holdout(correct) > 2.).all()

    # Missing positions cannot change any weighted spectrum or paired radiometric marginal.
    poisoned = np.where(mask[:,None],values, 1.e12)
    np.testing.assert_equal(spectrum(poisoned,mask),correct)
    control = spatial_shuffle(values,mask,rng)
    for i,keep in enumerate(mask):
        np.testing.assert_equal(np.sort(control[i,0][keep]),np.sort(values[i,0][keep]))
        np.testing.assert_equal(np.sort(control[i,1][keep]),np.sort(values[i,1][keep]))
        np.testing.assert_equal(control[i][:,~keep],values[i][:,~keep])

    rotated_rd = values.copy()
    rotated_rd[:,0] = np.cos(ortho+phase[:,0])
    actual = holdout(spectrum(rotated_rd,mask))
    assert (actual[:,0] < -2.).all() and (actual[:,1] > 2.).all()


if __name__ == "__main__":
    checks()
    print("Known spectral direction, rotated counterpart and mask invariance passed.")

