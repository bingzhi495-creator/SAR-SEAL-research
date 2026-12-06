from unittest import TestCase, main
import numpy as np

from study import compare_parts


class AperturePairTest(TestCase):
    def test_opposite_detectable_bins_cannot_confirm_each_other(self):
        first = np.array([[[16., 1., 1.]], [[16., 1., 1.]], [[16., 1., 1.]]])
        last = np.array([[[9., 1., 1.]], [[1., 9., 1.]], [[0., 0., 0.]]])
        common, independent, averaged = compare_parts(first, last)
        np.testing.assert_array_equal(common, [9., 1., 0.])
        np.testing.assert_array_equal(independent, [9., 9., 0.])
        np.testing.assert_array_equal(averaged, [12.5, 8.5, 8.])
        np.testing.assert_array_equal(compare_parts(first, last), compare_parts(last, first))


if __name__ == "__main__":
    main()
