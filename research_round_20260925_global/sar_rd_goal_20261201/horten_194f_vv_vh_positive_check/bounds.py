"""Derive exact or bounded positive matches from the frozen blind intersections."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
old_file = ROOT / "horten_dec07_194f_140336_blind_water" / "results.json"
blind_file = ROOT / "horten_194f_vv_vh_synchronous" / "results.json"


def derive():
    left, right = blind_file.read_bytes(), old_file.read_bytes()
    blind, old = json.loads(left), json.loads(right)
    result = {}
    for date_domain, arms in blind["blind_paired_output"].items():
        result[date_domain] = {}
        original_domain = "common_range" if date_domain == "common_range" else "inside_robust_main_3db"
        for arm, origins in arms.items():
            result[date_domain][arm] = {}
            for origin, readout in origins.items():
                count = readout["threshold_counts"]["synchronous"]["fixed_8db_post_merge"]
                same = readout["fixed_8db_shared_centres_vs_synchronous"]["vh"]
                prior = old["post_blind_associations"][original_domain]["compare"][origin]["six_with_8db"][arm]
                if any(prior.values()) or not 0 <= same <= count:
                    raise ValueError("Published overlap or known VH miss did not hold")
                result[date_domain][arm][origin] = {
                    "synchronous_alerts": count, "shared_with_vh": same,
                    "minimum_possible_positive_matches": 0,
                    "maximum_possible_positive_matches": min(count-same, 1),
                }
    return {"method": "Known VH fixed-gate misses plus exact blind synchronous/VH set intersection",
            "reference_count": 1, "blind_sha256": sha256(left).hexdigest(),
            "old_vh_association_sha256": sha256(right).hexdigest(),
            "applies_to_all_existing_spatial_radii_m": [120,200,240],
            "bounds_before_new_reference_read": result, "formal_scored_water_km2": 0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        out.write(json.dumps(derive(), indent=2, sort_keys=True)+"\n")
