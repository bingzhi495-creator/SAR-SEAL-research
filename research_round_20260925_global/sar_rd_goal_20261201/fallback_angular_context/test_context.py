"""Check that the angular feature detects a line independent of its heading."""
import numpy as np

from experiment import directional_context


def example(marks):
    center = np.zeros((1, 3))
    xy = np.array(((10, 0), (-10, 0), (0, 10), (0, -10)))
    return np.vstack((center, np.column_stack((marks, xy))))


if __name__ == "__main__":
    aligned = example([.5,.5,-.5,-.5])
    dispersed = example([.5,-.5,.5,-.5])
    geometry = directional_context(aligned, 0)
    control = directional_context(dispersed, 0)
    np.testing.assert_allclose(geometry[0, 0], control[0, 0])
    assert geometry[0, 1] > .5 and control[0, 1] < 1e-8
    aligned[:, 1:] = aligned[:, [2, 1]]
    np.testing.assert_allclose(directional_context(aligned, 0)[0, :2], geometry[0, :2])

