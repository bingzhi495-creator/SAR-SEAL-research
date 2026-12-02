"""Check that the counterfactual breaks neighboring structure without inventing cells."""
import unittest

import numpy as np

from probe_connectivity import CENTER, RADII, connections, pair_positions, ring_shuffle


class TestSpatialProbe(unittest.TestCase):
    def test_disconnected_bright_cells_do_not_count(self):
        mask = np.ones((1,25),bool)
        detached = np.zeros((1,2,25))
        cells = [0,1,2,3,4,20]
        detached[:, :, cells] = np.arange(6,0,-1)
        np.testing.assert_array_equal(connections(detached,mask), [[0.,0.]])
        near = detached.copy()
        near[:, :, 11] = 20
        near[:, :, 7] = 50
        assert np.all(connections(near,mask) > connections(detached,mask))
        mask[:, 7] = False
        with_spike = near.copy()
        with_spike[:, :, 7] = 1.e30
        np.testing.assert_array_equal(connections(near,mask),connections(with_spike,mask))

    def test_shared_relocation_preserves_support_marginals_and_pairs(self):
        original = np.arange(50).reshape(1,2,25)
        mask = np.ones((1,25),bool)
        mask[0, 20] = False
        altered = ring_shuffle(original,mask,np.random.default_rng(8))
        np.testing.assert_array_equal(altered[0,:,CENTER],original[0,:,CENTER])
        np.testing.assert_array_equal(altered[0,:,20],original[0,:,20])
        for ring in (1,2):
            sel = np.flatnonzero(mask[0] & (RADII==ring))
            self.assertEqual(sorted(map(tuple,original[0][:,sel].T)),
                             sorted(map(tuple,altered[0][:,sel].T)))
        self.assertFalse(np.array_equal(original,altered))

    def test_matching_uses_maximum_cardinality_before_gap(self):
        scores = np.array([0.,.14,.04,-.11])
        observed = np.full(4,20)
        roles = np.array([True,True,False,False])
        found = pair_positions(scores,observed,roles,.12)
        np.testing.assert_array_equal(found,[[0,3],[1,2]])
        observed[-1] = 10
        np.testing.assert_array_equal(pair_positions(scores,observed,roles,.12),[[0,2]])


if __name__ == "__main__":
    unittest.main()


