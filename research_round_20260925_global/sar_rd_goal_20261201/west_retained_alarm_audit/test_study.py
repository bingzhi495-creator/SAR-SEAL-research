import unittest
import numpy as np

from study import supported_removal


class SupportAudit(unittest.TestCase):
    def test_only_unambiguous_charged_alerts_can_be_removed(self):
        roles = np.array(["explicit_nonship", "unmatched", "unmatched", "tp", "duplicate", "ignored"])
        support = np.array([True, False, True, True, True, True])
        vessel_edge = np.array([False, False, True, True, True, False])
        self.assertEqual(supported_removal(roles, support, vessel_edge).tolist(),
                         [True, False, False, False, False, False])


if __name__ == "__main__":
    unittest.main()
