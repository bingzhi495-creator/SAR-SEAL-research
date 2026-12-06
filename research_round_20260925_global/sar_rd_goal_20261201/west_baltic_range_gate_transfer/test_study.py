import unittest
import numpy as np

from study import gate_readout


class BalticKernelTest(unittest.TestCase):
    def test_real_anchor_and_offset_control(self):
        values = np.ones((3, 64, 235))
        values[0, 23, 117] = 12.
        values[1, 23, 117] = 12.
        values[1, 23, 141] = 17.
        values[2, 23, 117] = 5.
        v = gate_readout(values)
        self.assertEqual(v[:,0].tolist(), [True, False, False])
        self.assertEqual(v[:,1].tolist(), [True, True, False])
        self.assertFalse(v[:,2:].any())
        np.testing.assert_array_equal(v,gate_readout(values*27.))


if __name__=="__main__":
    unittest.main()
