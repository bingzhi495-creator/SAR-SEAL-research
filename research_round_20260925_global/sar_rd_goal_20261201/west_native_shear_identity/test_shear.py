"""Small geometric controls for the sensor-aligned shape statistic."""
import numpy as np

from measure import compare, joint, moment


def check_axes():
    # An elliptical sheet aligned with the real sensor axes can have considerable width anisotropy and zero shear.
    rows, cols = np.mgrid[-3:4,-3:4]
    xy = (cols+1j*rows).ravel()
    field = np.exp(-cols**2/7. - rows**2/2.).ravel()
    ellipse = moment(xy,field,0.)
    shape = np.full((3,2,2),ellipse)
    unit = np.array([1.,1.,1.],dtype=complex)
    actual = compare(shape,unit)
    np.testing.assert_allclose(actual[:,0],0.,atol=1.e-12)
    assert (actual[:,1] > .10).all()
    rotate = np.exp(1j*.474)
    np.testing.assert_allclose(compare(shape*rotate**2,unit*rotate),actual,atol=1.e-12)


def check_consensus():
    forms = np.array([[[.4,.1],[.2,.3]],[[.4,-.1],[.2,-.3]],[[.4,.1],[.2,-.3]]])
    value = joint(forms)
    np.testing.assert_allclose(value,[.03,-.06,-.06])
    forms[0,1,1] = np.nan
    assert np.isnan(joint(forms)[0])


if __name__ == "__main__":
    check_axes()
    check_consensus()
    print("Sensor axis, global rotation, contour consensus and missing controls passed.")

