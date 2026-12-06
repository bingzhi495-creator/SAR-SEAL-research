import json
import unittest
from pathlib import Path
import tempfile

import numpy as np

from transfer import residual_winners


class ResidenceTest(unittest.TestCase):
    def test_integer_peak_location_is_label_independent_and_wraps_frequency(self):
        distances = np.array([300., 300.2, 301.])
        folded = np.array([63.8, .7, 60.])
        result = residual_winners(300, 0, distances, folded, 1.)
        self.assertEqual([k for k,_ in result], [1, 0, 0])
        self.assertAlmostEqual(result[1][1], .04, places=10)

    def test_verify_scores_accepts_changed_transport_hash_and_size(self):
        from transfer import verify_scores

        first = {"count": 3, "public_AIS_receipt": {"records": 91, "sha256": "first", "bytes": 8253}}
        replay = {"count": 3, "public_AIS_receipt": {"records": 91, "sha256": "replay", "bytes": 8252}}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "result.json"
            path.write_text(json.dumps(first), encoding="utf-8")
            self.assertEqual(verify_scores(path, replay)["changed_top_level_fields"], ["public_AIS_receipt"])
            with self.assertRaisesRegex(ValueError, "count"):
                verify_scores(path, {**replay, "count": 4})
            with self.assertRaisesRegex(ValueError, "public_AIS_receipt"):
                verify_scores(path, {**replay, "public_AIS_receipt": {"records": 92, "sha256": "replay", "bytes": 8252}})
