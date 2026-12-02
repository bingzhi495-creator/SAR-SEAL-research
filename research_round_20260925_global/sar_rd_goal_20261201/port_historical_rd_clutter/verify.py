"""Repeat both stages in a temporary location and verify the published anonymous tables."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from lock import HERE, audit, receipt, lock, write
from score import score


def verify(data, project):
    old = audit.read(HERE/"lock.json")
    expected = audit.read(HERE/"results.json")
    assert expected["lock_sha256"] == receipt(HERE/"lock.json")
    with TemporaryDirectory(prefix="port_historical_rd_clutter_") as temporary:
        cache = Path(temporary)
        lock(data, project, cache, output=cache/"lock.json")
        assert (cache/"lock.json").read_bytes() == (HERE/"lock.json").read_bytes()
        assert score(data,cache) == expected
    entries = 0
    for case, day in expected["results"].items():
        registration = old["days"][case]
        assert registration["paired_sham_support"] <= registration["historical_support"] <= registration["anchors"]
        for r in day["groups"].values():
            for entry in r["arms"].values():
                assert 0 <= entry["fixed_z4_known_matches"] <= entry["fixed_z4_alarms"] <= registration["anchors"]
                for code, counts in entry["at_cap"].items():
                    hits = [counts[str(g)] for g in (20,50,120)]
                    assert hits == sorted(hits) and max(hits) <= min(int(code),r["references"])
                    entries += len(hits)
    return dict(candidates_and_lock_recomputed_exactly=True, repeated_score_matches=True,
                fixed_prior_counts_reproduced=True, anonymous_fixed_cap_match_cells_checked=entries,
                formal_confirmation_scored=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    a=p.parse_args()
    write(HERE/"verification.json",verify(a.data,a.project))

