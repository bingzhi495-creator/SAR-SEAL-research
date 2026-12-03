from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_curve import designs


def main():
    curve = np.array([
        [[.5, .47, .46, .45], [.5, .39, .38, .35]],
        [[.5, .47, .46, .45], [.5, .39, .38, np.nan]],
        [[.79, .48, .48, .48], [.5, .46, .46, .46]],
    ], dtype=float)
    row = {"calls": np.zeros((3, 3)), "offsets": np.arange(3),
           "local": np.ones((3, 2)), "valid": np.ones(3, bool)}
    use, inputs, gate = designs(row, curve, np.zeros(3))
    np.testing.assert_array_equal(use, [True, False, True])
    np.testing.assert_array_equal(gate["long_time_gate"], [True, False, False])
    np.testing.assert_array_equal(gate["long_time_gate_east"], [False, False, True])
    np.testing.assert_array_equal(gate["single_level_045"], [True, False, True])
    assert inputs["curve"][0, -1] > inputs["curve_east"][0, -1]
    assert np.all(inputs["level_only"][:, -2:] == 0)
    print("Long persistence, steep decay and common-support controls passed")


if __name__ == "__main__":
    main()
