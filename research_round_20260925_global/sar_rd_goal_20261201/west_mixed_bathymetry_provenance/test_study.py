import unittest

import numpy as np

from study import aggregate, grid_cells


class Provenance(unittest.TestCase):
    def test_same_cell_mixed_roles_and_a_missing_response(self):
        cells = grid_cells(np.array([3.00201, 3.00205, 3.01]), np.array([6.00204, 6.00215, 6.01]))
        known, same, absent = map(tuple, cells)
        self.assertEqual(known, same)
        self.assertNotEqual(known, absent)
        report = aggregate(cells, {known: (14, -8), absent: (None, None)},
                           np.array([-5., -12., -33.]), np.array(['tp', 'explicit_nonship', 'unmatched']),
                           np.array([True, True, False]))
        self.assertEqual(report['all']['tp']['alignment']['both_shallow'], 1)
        self.assertEqual(report['all']['explicit_nonship']['source_classes']['direct'], 1)
        self.assertEqual(report['all']['unmatched']['alignment']['missing'], 1)
        self.assertEqual(report['outside_facility']['unmatched']['n'], 0)
