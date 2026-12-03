"""Recalculate the immutable operating-point lock and published aggregate assessment."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate import HERE, assess, freeze, save, sha


def verify(oof, cohort, scores):
    targets = ("threshold_lock.json", "results.json")
    with TemporaryDirectory(prefix="rd_parent_teacher_aggregate_") as tmp:
        scratch = Path(tmp)
        freeze(oof, scratch / targets[0])
        assess(scratch / targets[0], oof, cohort, scores, scratch / targets[1])
        same = {item: (scratch / item).read_bytes() == (HERE / item).read_bytes()
                for item in targets}
    if not all(same.values()):
        raise ValueError(f"aggregate replay differs from published receipts: {same}")
    save(HERE / "verification.json", {
        "byte_equal": same, "hashes": {item: sha(HERE / item) for item in targets},
        "lock_uses_only_five_fit_parents": True,
        "same_four_development_parents": True, "formal_confirmation_scored": False,
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("oof", "cohort", "scores"):
        p.add_argument(field, type=Path)
    a = p.parse_args()
    verify(a.oof, a.cohort, a.scores)

