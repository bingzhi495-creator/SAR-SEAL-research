"""Verify equal eligibility, conjunctions, and falling back on the original score."""
import numpy as np

from joint import ARMS, conjunction


def test_control_geometry():
    measured = np.array([[8,8,60,61],[8,8,61,60],[9,10,58,58],[20,20,0,0]],float)
    local = np.full((4,2,9),8.)
    local[:2,0,4] = 10
    local[2,1,4] = 11
    local[3,:,4] = 99
    local[3,1,0] = np.nan
    ready,votes = conjunction(measured,local)
    np.testing.assert_array_equal(ready,[True,True,True,False])
    expect = ([True,False,False,False],[False,True,False,False],
              [False,False,True,False],[True,False,True,False],[True,True,False,False])
    for key,want in zip(ARMS,expect,strict=True):
        np.testing.assert_array_equal(votes[key],want)
    swapped = measured.copy()
    swapped[:,2:] = swapped[:,[3,2]]
    _, reverse = conjunction(swapped,local)
    np.testing.assert_array_equal(reverse["joint_rotated_peaks"],votes["joint"])


if __name__=="__main__":
    test_control_geometry()
