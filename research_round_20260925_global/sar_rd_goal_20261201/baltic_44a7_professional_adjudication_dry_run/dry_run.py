"""Audit the existing blank kit and exercise scoring with synthetic local-metre controls."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.distance import cdist


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
KIT_CODE = PUBLIC / "baltic_44a7_offline_blind_review"
PILOT = PUBLIC / "baltic_44a7_paired_reader_pilot"
IMAGE_RADII_M = (50, 100)
RECONCILIATION_RADII_M = (120, 200, 240)
BOAT = "vessel_like"
UNCLASSIFIED = "unclassified"
ARTIFACT = "likely_infrastructure_or_artifact"


def read(path):
    return json.loads(path.read_bytes())


def require(test, message):
    if not test:
        raise ValueError(message)


@dataclass(frozen=True)
class Mark:
    source: str
    xy: tuple
    label: str


@dataclass(frozen=True)
class Reference:
    source: str
    window: str
    xy: tuple
    before_s: int
    after_s: int
    three_positions_inside: bool = True

    def strict(self):
        return (0 <= self.before_s <= 30 and 0 <= self.after_s <= 30
                and self.three_positions_inside)


@dataclass(frozen=True)
class Alarm:
    source: str
    window: str
    xy: tuple
    supported: bool = True


def matrices(a, b):
    first = np.array([row.xy for row in a], dtype=float).reshape(-1, 2)
    second = np.array([row.xy for row in b], dtype=float).reshape(-1, 2)
    return cdist(first, second)


def match_readers(first, second, assign, radius):
    eligible = np.array([[a.source == b.source for b in second] for a in first], dtype=bool)
    distance = matrices(first, second)
    pairs = assign(np.where(eligible, distance, np.inf), radius)
    categories = Counter((first[i].label, second[j].label) for i, j in pairs.items())
    joint = [Mark(first[i].source, tuple((np.asarray(first[i].xy) + second[j].xy) / 2),
                  BOAT if first[i].label == second[j].label == BOAT else UNCLASSIFIED)
             for i, j in pairs.items()]
    same = sum(number for (a, b), number in categories.items() if a == b)
    return joint, {
        "reader_a_marks": len(first), "reader_b_marks": len(second),
        "paired": len(pairs), "unmatched_reader_a": len(first) - len(pairs),
        "unmatched_reader_b": len(second) - len(pairs),
        "matched_label_agreements": same,
        "label_agreement_given_match": same / len(pairs) if pairs else None,
        "object_set_dice": 2 * len(pairs) / (len(first) + len(second)) if first or second else None,
        "both_vessel_like": categories[BOAT, BOAT],
    }


def reconcile(consensus, references, alarms, assign, radius):
    strict = [row for row in references if row.strict()]
    covered = [row for row in alarms if row.supported]
    image_distance = matrices(consensus, strict)
    alarm_distance = matrices(consensus, covered)
    ais_alarm_distance = matrices(strict, covered)
    image_ais_source = [[p.source == q.source for q in strict] for p in consensus]
    image_rd_source = [[p.source == q.source for q in covered] for p in consensus]
    same_window = [[(p.source, p.window) == (q.source, q.window) for q in covered]
                   for p in strict]
    ia = assign(np.where(np.asarray(image_ais_source).reshape(image_distance.shape),
                         image_distance, np.inf), radius)
    ir = assign(np.where(np.asarray(image_rd_source).reshape(alarm_distance.shape),
                         alarm_distance, np.inf), radius)
    ar = assign(np.where(np.asarray(same_window).reshape(ais_alarm_distance.shape),
                         ais_alarm_distance, np.inf), radius)
    both = ia.keys() & ir.keys()
    consistent = {i for i in both if ar.get(ia[i]) == ir[i]}
    covered_ais_matches = set(ar.values())
    image_match_alarms = set(ir.values())
    return {
        "strict_ais_references": len(strict), "out_of_rule_ais_excluded": len(references) - len(strict),
        "covered_alarms": len(covered), "outside_support_alarms_excluded": len(alarms) - len(covered),
        "image_to_ais": len(ia), "image_to_rd": len(ir), "same_group_window_ais_to_rd": len(ar),
        "paired_image_linked_to_both": len(both), "same_triplet": len(consistent),
        "triad_inconsistent": len(both - consistent),
        "alarms_with_image_only_support": len(image_match_alarms - covered_ais_matches),
        "unresolved_alarms_no_ais_or_paired_image": len(covered) - len(covered_ais_matches | image_match_alarms),
    }


def test_controls(assign, validator):
    a = [
        Mark("103D", (0, 0), BOAT), Mark("103D", (400, 0), UNCLASSIFIED),
        Mark("103D", (800, 0), ARTIFACT), Mark("E717", (0, 0), BOAT),
        Mark("E717", (1200, 0), BOAT), Mark("E717", (1800, 0), BOAT),
    ]
    b = [
        Mark("103D", (20, 0), BOAT), Mark("103D", (420, 0), BOAT),
        Mark("103D", (804, 0), ARTIFACT), Mark("E717", (80, 0), BOAT),
        Mark("E717", (1210, 0), BOAT), Mark("103D", (1800, 0), BOAT),
    ]
    strict, by_radius = match_readers(a, b, assign, 50)
    _, broad = match_readers(a, b, assign, 100)
    require((by_radius["paired"], by_radius["matched_label_agreements"],
             by_radius["both_vessel_like"], by_radius["unmatched_reader_a"]) == (4, 3, 2, 2),
            "50 m source-local matching did not reproduce synthetic control")
    require((broad["paired"], broad["matched_label_agreements"], broad["both_vessel_like"]) == (5, 4, 3),
            "100 m source-local matching did not reproduce synthetic control")
    refs = [
        Reference("103D", "W1", (14, 0), 3, 5),
        Reference("E717", "W4", (1310, 0), 3, 5),
        Reference("103D", "W2", (400, 0), 31, 2),
        Reference("103D", "W1", (800, 0), 5, 5, three_positions_inside=False),
        Reference("E717", "W8", (1700, 0), 4, 4),
    ]
    rd = [
        Alarm("103D", "W1", (27, 0)), Alarm("103D", "W2", (410, 0)),
        Alarm("E717", "W7", (1208, 0)), Alarm("E717", "W4", (1360, 0)),
        Alarm("E717", "W8", (1740, 0), supported=False), Alarm("103D", "W8", (5000, 0)),
    ]
    only_vessels = [point for point in strict if point.label == BOAT]
    actual = {str(radius): reconcile(only_vessels, refs, rd, assign, radius)
              for radius in RECONCILIATION_RADII_M}
    diagnostic = actual["200"]
    require((diagnostic["image_to_ais"], diagnostic["image_to_rd"],
             diagnostic["same_group_window_ais_to_rd"], diagnostic["same_triplet"],
             diagnostic["triad_inconsistent"]) == (2, 2, 2, 1, 1),
            "Synthetic competing alarm should break one otherwise close triad")
    require((diagnostic["out_of_rule_ais_excluded"], diagnostic["outside_support_alarms_excluded"],
             diagnostic["alarms_with_image_only_support"],
             diagnostic["unresolved_alarms_no_ais_or_paired_image"]) == (2, 1, 1, 2),
            "Synthetic unobserved alarm accounting did not agree")
    cross = assign(np.array([[10.0, 40.0], [20.0, np.inf]]), 50)
    require(cross == {0: 1, 1: 0}, "Match count must take priority over greedy shortest edge")
    require(reconcile([], refs, rd, assign, 200)["image_to_rd"] == 0,
            "Empty image marks must not create matched alarms")
    return {"synthetic_only": True, "image_50_m": by_radius, "image_100_m": broad,
            "joint_rules_by_radius_m": actual, "maximum_cardinality_check": True,
            "empty_consensus_check": True,
            "local_record_parser": test_structural_input(validator)}


def test_structural_input(validator):
    site = "103D/tile-001"
    mask = bytes([1]) + bytes(12_799)
    masks = {site: (mask, 1)}
    version = "SYNTHETIC-MASK-ONLY"
    shape = {"format": validator["FORMAT"], "role": "A", "exported_as": "complete",
             "corpus_sha256": version, "records": {site: {
                 "status": "complete", "visibility": "clear", "note": "synthetic only",
                 "marks": [{"x": 0, "y": 0, "kind": BOAT, "confidence": "high", "pol": "both",
                            "evidence": "synthetic marker on a one-pixel fabricated mask", "duplicate": ""}]}}}
    with TemporaryDirectory(prefix="44a7_parser_synthetic_") as tmp:
        path = Path(tmp) / "synthetic.json"
        path.write_text(json.dumps(shape), encoding="utf-8")
        require(validator["record"](path, "A", version, masks)["by_source"]["103D"]["mark_count"] == 1,
                "Synthetic valid marker failed structural parser")
        shape["records"][site]["marks"][0]["x"] = 1
        path.write_text(json.dumps(shape), encoding="utf-8")
        try:
            validator["record"](path, "A", version, masks)
        except ValueError:
            return {"valid_synthetic_mark_accepted": True, "outside_mask_synthetic_mark_rejected": True}
    raise ValueError("Synthetic outside-mask marker was accepted")


def audit(kit_path):
    validator = runpy.run_path(str(KIT_CODE / "validate.py"))
    base = runpy.run_path(str(PILOT / "study.py"))
    corpus_hash, masks = validator["kit"](kit_path)
    summary = {}
    for source in ("103D", "E717"):
        sizes = [size for key, (_, size) in masks.items() if key.startswith(source + "/")]
        summary[source] = {"panels": len(sizes), "active_tiles": sum(size > 0 for size in sizes),
                           "water_pixels": sum(sizes), "area_km2": sum(sizes) * 12.5 ** 2 / 1e6}
    prep = read(KIT_CODE / "preparation.json")
    lock = read(PILOT / "reader_lock.json")
    pilot = read(PILOT / "results.json")
    cross = read(PILOT / "reader_input_verification.json")
    triad = read(PILOT / "triad.json")
    lock_hash = sha256((PILOT / "reader_lock.json").read_bytes()).hexdigest()
    pair_hash = sha256((PILOT / "results.json").read_bytes()).hexdigest()
    total_area = sum(row["area_km2"] for row in summary.values())
    actual_humans = prep["actual_readers"]
    roles = [lock["reader_one_role"], lock["reader_two_role"]]
    require(corpus_hash == prep["corpus_sha256"] and np.isclose(total_area, prep["total_reviewable_water_km2"]),
            "Kit does not reproduce authoritative area and corpus hashes")
    require(actual_humans == 0 and prep["no_marks"] and not prep["formal_confirmation_scored"],
            "Preparation status changed and needs new independent checking")
    require(roles == ["independent_visual_model_pass"] * 2
            and not any(item["formal_confirmation_scored"] for item in (lock, pilot, cross, triad))
            and lock_hash == pilot["reader_lock_sha256"] == cross["reader_aggregate_sha256"]
            and pair_hash == triad["original_two_way_result_sha256"],
            "Pilot receipt identity or model status failed")
    covered = sum(row["common_active_tiles"] for row in lock["source_review_scope"].values())
    require(covered < sum(row["active_tiles"] for row in summary.values()), "Pilot appears to claim full coverage")
    return {
        "actual_review_status": {
            "verified_kit_sha256": corpus_hash, "verified_preview_panels": len(masks),
            "reviewable_by_source": summary, "reviewable_total_km2": total_area,
            "verified_professional_readers": actual_humans, "verified_professional_completed_exports": 0,
            "paired_reader_model_roles": roles, "model_pilot_common_valid_source_tiles": covered,
            "model_pilot_common_area_km2": lock["conditional_focused_review_km2"],
            "model_pilot_result_eligible_as_professional": False, "formal_confirmation_scored": False,
            "open_input_only_model_pilot_receipt_chain_verified": True, "real_raw_or_ais_rows_read": 0,
        },
        "synthetic_controls": test_controls(base["assignments"], validator),
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("offline_kit", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.offline_kit), indent=2, sort_keys=True, allow_nan=False))
