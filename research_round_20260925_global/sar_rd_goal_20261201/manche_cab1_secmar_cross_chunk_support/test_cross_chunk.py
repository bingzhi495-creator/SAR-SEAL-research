import numpy as np
import unittest

from cross_chunk import merge_window


class CrossChunkTest(unittest.TestCase):
    def test_preserves_absolute_pulse_order_and_column_offsets(self):
        row, col = np.indices((8,12))
        source = row*100+col
        tiles = {(r,c):source[r*4:(r+1)*4,c*4:(c+1)*4] for r in range(2) for c in range(3)}
        header = {"cy":4,"cx":4}
        snippet = merge_window(header,tiles,3,3,9,3)
        np.testing.assert_array_equal(snippet,source[3:6,3:9])


if __name__=="__main__":
    unittest.main()
