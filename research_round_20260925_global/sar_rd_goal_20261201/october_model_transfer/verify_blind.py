"""Verify the sealed, label-free October output against its independently built search domain."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from shapely import contains_xy, from_wkb


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", required=True, type=Path)
    parser.add_argument("--grids", required=True, type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    manifest = json.loads((here / "manifest.json").read_text())
    domain = json.loads(args.domain.read_text())
    file = here / "private/blind_positions.npz"
    assert manifest["positions_digest"] == digest(file)
    assert manifest["domain_receipt"] == digest(args.domain)
    assert manifest["uses_broadcast"] is False and domain["uses_broadcast"] is False
    assert manifest["registered_model_receipt"] == digest(here / "registration.json")
    polys = {}
    for group in domain["groups"]:
        filename = f"domain_{group}.wkb"
        geom_file = args.grids / filename
        assert digest(geom_file) == domain["private_file_commitments"][filename]
        polys[group] = from_wkb(geom_file.read_bytes())
    counts = {}
    with np.load(file, allow_pickle=False) as values:
        for method, record in manifest["methods"].items():
            rows = values[method]
            assert rows.shape == (record["alarms"], 4) and np.isfinite(rows).all()
            assert np.all(np.diff(rows[:, 3]) <= 0)
            assert not cKDTree(rows[:, 1:3]).query_pairs(240)
            groups = Counter(map(int, rows[:, 0]))
            assert groups == {int(k): v for k, v in record["by_group"].items()}
            for g in groups:
                same = rows[rows[:, 0] == g]
                assert contains_xy(polys[g], same[:, 1], same[:, 2]).all()
            if method.endswith("_threshold"):
                assert np.all(rows[:, 3] >= record["threshold"])
                capped = values[method.removesuffix("_threshold") + "_low"]
                prior_prefix = min(len(rows), len(capped))
                assert np.array_equal(rows[:prior_prefix], capped[:prior_prefix])
            else:
                assert len(rows) <= record["total_alarm_cap"] == int(domain["combined_exposure_km2"] // 100)
            counts[method] = len(rows)
    assert len(counts) == 8
    result = dict(method_count=len(counts), records_checked_including_shared_points=sum(counts.values()),
                  all_within_independently_built_group_domain=True, exclusion_radius_m=240,
                  descending_order_and_threshold_budget_nesting_verified=True,
                  domain_and_predictions_commitments_verified=True, uses_october_ship_references=False)
    (here / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
