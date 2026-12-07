"""Reproduce the frozen blind 194F results before matching one prior known positive."""
from argparse import ArgumentParser
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys

from shapely.geometry import Point

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BLIND = ROOT / "horten_194f_vv_vh_synchronous"
OLD = ROOT / "horten_dec07_194f_140336_blind_water"
sys.path.insert(0, str(BLIND))
import blind
sys.path.pop(0)

SAVED_BLIND_SHA = "3c96b960010b3b3c9ecd96bb7b829e936959abafaa1110841e14e975f1705978"
PROTOCOL_SHA = "0b634d1046204e0ca2861d32240d6ebd95cdbf49a26c0dfdcc587c66ac1a288c"
OLD_DOMAIN = {"common_range": "common_range", "robust_main_3db": "inside_robust_main_3db"}


def write_json(path, info):
    body = (json.dumps(info, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    with path.open("xb") as h:
        h.write(body)


def check(path, commit_path):
    protocol = (HERE/"PROTOCOL_ZH.md").read_bytes()
    locked_bytes = (BLIND/"results.json").read_bytes()
    if sha256(protocol).hexdigest() != PROTOCOL_SHA or sha256(locked_bytes).hexdigest() != SAVED_BLIND_SHA:
        raise ValueError("Comparison protocol or existing frozen dual-pol result differs")
    locked_blind = json.loads(locked_bytes)
    old_vh = json.loads((OLD/"results.json").read_bytes())
    base = blind.B

    def finish(receipt, rows, domains, echoes, context):
        if receipt != locked_blind:
            raise ValueError("Full old blind receipt failed to reproduce; references not queried")
        coverage, catalogue, charts, water, lock = context
        reductions = {
            domain: {origin: {arm: blind.select(echoes[arm, origin], rows, ids) for arm in blind.ARMS}
                     for origin in lock["origins_m"]}
            for domain, ids in domains.items()
        }
        digest = sha256(json.dumps(reductions, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        write_json(commit_path, {"protocol_sha256": PROTOCOL_SHA, "old_blind_sha256": SAVED_BLIND_SHA,
                                  "before_reference_query": True, "anonymous_candidate_order_sha256": digest})
        print("Locked blind order", digest, flush=True)
        lo, hi = map(datetime.fromisoformat, lock["geometry_based_windows"]["main"]["clock_bounds_utc"])
        midpoint = lo + (hi-lo)/2
        positions = []

        def capture(key, resolve):
            if key == blind.W.BURST:
                positions.append(base["TO_UTM"].transform(*resolve(midpoint)))

        evidence = blind.A.actual_independent(coverage, catalogue, charts, capture)
        if len(positions) != 1 or evidence["unique_positive_references_across_both_bursts"] != 1:
            raise ValueError("Expected exactly one independently verified reference")
        x, y = positions[0]
        positive = {}
        for domain, origins in reductions.items():
            inside = water.covers(Point(x,y)) and any(
                max(abs(x-rows[i][0]), abs(y-rows[i][1])) <= base["STEP"]/2
                for i in domains[domain])
            if int(inside) != old_vh["post_blind_associations"][OLD_DOMAIN[domain]]["known_independent_positive_in_scanned_cells"]:
                raise ValueError("Positive reference coverage changed")
            positive[domain] = {"known_reference_in_domain": int(inside), "origins": {}}
            for origin, arms in origins.items():
                outputs = {}
                for arm, modes in arms.items():
                    outputs[arm] = {}
                    for mode, cuts in modes.items():
                        result = {}
                        for cut, ids in cuts.items():
                            matched = {str(r): int(inside and any(
                                (x-rows[i][0])**2+(y-rows[i][1])**2 <= r*r for i in ids)) for r in base["DIST"]}
                            result[cut] = {"candidates": len(ids), "known_match": matched,
                                           "identity_unknown": {r:len(ids)-n for r,n in matched.items()}}
                        outputs[arm][mode] = result
                    old = old_vh["post_blind_associations"][OLD_DOMAIN[domain]]["compare"][origin]
                    old_equal = old_vh["blind_counts"][OLD_DOMAIN[domain]][origin]["equal_budget"]["both_windows_count"]
                    for left,right in (("six_only","six_only"),("fixed_8db","six_with_8db"),
                                       ("top_at_vh_fixed_8db","equal_budget")):
                        v = outputs[arm]["vh"][left]
                        if right == "equal_budget" and v["candidates"] != old_equal:
                            continue
                        if v["known_match"] != old[right][arm]:
                            raise ValueError("VH known-positive matches disagree with previous reference replay")
                positive[domain]["origins"][origin] = outputs
        result = {"protocol_sha256": PROTOCOL_SHA, "old_blind_sha256": SAVED_BLIND_SHA,
                  "anonymous_candidate_order_sha256": digest, "reference_clock_utc": midpoint.isoformat(),
                  "known_independent_reference_count": len(positions), "reference_evidence_aggregates_matched": True,
                  "known_positive_scope_by_domain": positive, "formal_independently_scored_water_km2": 0,
                  "research_area_km2": {k:sum(rows[i][2] for i in v)/1e6 for k,v in domains.items()},
                  "exported_target_or_candidate_coordinates": 0}
        write_json(path, result)

    blind.run(consumer=finish)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--blind-commit", required=True, type=Path)
    opts = cli.parse_args()
    check(opts.output, opts.blind_commit)
