"""Check cell ownership, the family budget, and a missing metric fallback."""

from unittest.mock import patch

import numpy as np

from sampling import CORE_METRICS, MODEL_METRICS, pixel_indexes, sample_points


def cell_ownership():
    t, r, c = pixel_indexes(np.array([[3.5, 5.5], [4., 5.], [0., 0.], [-1., -2.]]))
    assert t.tolist() == ["N04E005", "N04E005", "N00E000", "S01W002"]
    assert r.tolist() == [600, 0, 0, 0]
    assert c.tolist() == [600, 0, 0, 0]


def matched_family():
    groups = {"first": (np.array([[500_000., 0.]]), 31), "empty": (np.empty((0, 2)), 31)}

    def meta(key):
        return (404, 0) if key[1] == "COH48" else (200, 100)

    def read(tile, metric, rows, columns, expected):
        assert expected == 100 and metric != "COH48"
        return np.full(len(rows), .6, dtype=np.float32)

    with patch("sampling.metadata", meta), patch("sampling.read_pixels", read):
        out, info = sample_points(groups, extra_metrics=MODEL_METRICS, budget_bytes=300)
    assert info["unread_due_to_budget"] == list(MODEL_METRICS)
    assert info["metrics"] == list(CORE_METRICS)
    assert out["first"].shape == (1, 1, 4) and out["empty"].shape == (0, 1, 4)
    np.testing.assert_allclose(out["first"][0, 0, :3], .6)
    assert np.isnan(out["first"][0, 0, 3])
    assert info["coverage"]["first"]["center_all_required"] == 0
    assert info["coverage"]["first"]["center_per_metric"]["COH12"] == 1


if __name__ == "__main__":
    cell_ownership()
    matched_family()
