"""Check native-cell lookup and the difference between a link and a diagonal."""
import numpy as np

from local_shape import CENTER, connected_count, global_cells, neighborhood, shape, tile_codes


def check_pixels():
    # One arbitrary native pixel center plus fixed fractional offsets.
    ref = np.array([6.1234,3.2346])
    base = global_cells(ref)
    a,b = neighborhood(ref)
    assert np.array_equal(a[CENTER],base)
    assert a.shape==(25,2) and b.shape==(4,2)
    assert (np.abs(b-base).sum(axis=1)<=1).all()
    assert np.sum((b!=base).any(axis=1))==2
    np.testing.assert_array_equal(tile_codes(global_cells([[6.2,3.2],[5.99,3.2],[6.2,4.01]])),
                                 ["N07E003","N06E003","N07E004"])


def check_connected():
    p = np.full((5,5),3.)
    p[2,2]=70.
    p[3,3]=90.
    assert connected_count(p)==(1,False)
    p[3,2]=63.
    assert connected_count(p)==(3,False)
    p[4,2]=65.
    assert connected_count(p)==(4,True)
    stats = shape(p.reshape(1,25),np.full((1,4),4.))[0]
    assert stats[0]==70 and stats[1]==67 and stats[2]==3 and stats[3]==3
    assert np.array_equal(stats[4:6],[4,1])


if __name__ == "__main__":
    check_pixels()
    check_connected()
    print("Native cell boundaries and four-neighbor connected controls passed.")

