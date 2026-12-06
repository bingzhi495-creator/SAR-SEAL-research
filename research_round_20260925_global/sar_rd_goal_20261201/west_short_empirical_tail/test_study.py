from unittest import TestCase, main
import numpy as np

from study import tail


class TailReadoutTest(TestCase):
    def test_repeated_returns_and_impulses_have_same_peak_but_different_sum(self):
        data = np.ones((2,16,5),complex)
        data[0,2:6,2] = 2.
        data[1,4,2] = 2.
        outcome = tail(data)
        self.assertGreater(outcome[0,0],outcome[1,0])
        self.assertEqual(outcome[0,1],outcome[1,1])
        self.assertGreater(outcome[0,2],outcome[1,2])
        np.testing.assert_allclose(tail((2-3j)*data),outcome,atol=1e-12)


if __name__=="__main__":
    main()
