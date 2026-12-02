"""Confirm guarded two-ring heads do not modify candidates lacking measurements."""

import unittest
import numpy as np

from study import apply_penalty, pair_indices


class JointTailTests(unittest.TestCase):
    def test_fallback(self):
        v = np.array([.1,.25,.9])
        n = apply_penalty(v, np.array([True,False,True]), np.array([.02,.4]))
        np.testing.assert_allclose(n,[.08,.25,.5])

    def test_one_to_one_and_caliper(self):
        s=np.array([.02, .10, .70, -.01, .16, .87])
        mark=np.array(["tp","tp","tp","explicit_nonship","explicit_nonship","explicit_nonship"])
        m=pair_indices(s, mark, np.ones(6,bool), -.10)
        self.assertEqual(len(m),2)
        np.testing.assert_allclose(abs(s[m[:,0]]-s[m[:,1]]),[.03,.06])


if __name__ == "__main__":
    unittest.main()

