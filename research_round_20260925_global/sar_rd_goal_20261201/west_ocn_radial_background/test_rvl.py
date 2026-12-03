"""Check nearest-cell geographic and native ocean validity independently."""

from unittest.mock import patch

import numpy as np

from audit_rvl import FEATURES, sample_products


def run():
    cells = np.array([[0., 0.], [1000., 0.], [8000., 0.]])
    field = {name: np.array([1., 2., 3.]) for name in FEATURES}
    field["rvlLandFlag"] = np.array([0., 1., 0.])
    groups = {"fixture": np.array([[550., 0.], [0., 0.], [5000., 0.]])}
    with patch("audit_rvl.product_cells", return_value=(cells, field, {})):
        sampled, _ = sample_products(
            ("fixture",), 31, groups, offsets=np.array([[0., 0.], [8000., 0.]])
        )
    fresh = sampled["fixture"]
    np.testing.assert_array_equal(fresh["geographic"][:, 0], [True, True, False])
    np.testing.assert_array_equal(fresh["ready"], [[False, True], [True, True], [False, False]])
    np.testing.assert_allclose(fresh["rvlRadVel"][1], [1., 3.])
    assert np.isnan(fresh["rvlRadVel"][0, 0])


if __name__ == "__main__":
    run()
