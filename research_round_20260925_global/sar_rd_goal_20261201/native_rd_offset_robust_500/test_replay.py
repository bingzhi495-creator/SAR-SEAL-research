"""Check that fold execution order is the only permitted lock difference."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import json

from duration import check_replay


class ReplayVerificationTest(unittest.TestCase):
    def test_reordered_folds_pass_and_changed_scores_fail(self):
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            original = root / "original"
            replayed = root / "replayed"
            original.mkdir()
            replayed.mkdir()
            self.write_receipts(original, {"A": 1, "B": 2}, 16)
            self.write_receipts(replayed, {"B": 2, "A": 1}, 16)
            report = check_replay(original, replayed)
            self.assertTrue(report["semantic_match"])
            self.assertFalse(report["byte_exact_against_original"])
            self.write_receipts(replayed, {"A": 1, "B": 2}, 17)
            with self.assertRaises(ValueError):
                check_replay(original, replayed)

    @staticmethod
    def write_receipts(path, folds, errors):
        lock = json.dumps({"folds": folds, "rules": {"threshold": .5}}).encode("utf8")
        (path / "lock.json").write_bytes(lock)
        result = dict(locked_errors=errors, lock_sha256=sha256(lock).hexdigest())
        (path / "results.json").write_text(json.dumps(result), encoding="utf8")


if __name__ == "__main__":
    unittest.main()
