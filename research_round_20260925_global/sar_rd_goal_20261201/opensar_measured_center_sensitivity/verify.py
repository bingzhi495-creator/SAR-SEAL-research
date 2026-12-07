"""Offline verification of the fixed windows, calibration and paired change arithmetic."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


ARMS = {"equal_object", "brightness", "zero", "average"}
SHIFTS = {"pulse_minus4", "pulse_plus4", "range_minus2", "range_plus2"}
POSITIONS = SHIFTS | {"nominal", "maximum_five", "minimum_five"}


def verify(folder):
    record = json.loads((folder / "receipt.json").read_bytes())
    prior = folder.parent / "opensar_iw3_exposure_weighting"
    sources = {folder / "PROTOCOL_ZH.md": "protocol_sha256", prior / "calibration.json": "calibration_sha256"}
    for path, key in sources.items():
        if sha256(path.read_bytes()).hexdigest() != record[key]:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")
    before = json.loads((prior / "receipt.json").read_bytes())["results"]
    paired_checks = 0
    for mother, scopes in record["results"].items():
        for swath, detail in scopes.items():
            counts = detail["support"]
            for role, group in counts.items():
                categories = ("common_five_positions", "only_shift_support_failed",
                              "only_expanded_nonship_box_overlap", "both_conditions_failed")
                if sum(group[key] for key in categories) != group["eligible_both_centers"]:
                    raise ValueError("Missing or counted-twice support exclusion")
                if group["support_failures_by_position"]["nominal"]:
                    raise ValueError("Unexpected lost nominal physical support")
            if set(detail["arms"]) != ARMS:
                raise ValueError("Missing analysis arm")
            for arm, locations in detail["arms"].items():
                if detail["nominal_full_two_center_group"][arm] != before[mother][swath]["0"][arm]["locked"]["5"]:
                    raise ValueError("Prior nominal outcome differs")
                if set(locations) != POSITIONS:
                    raise ValueError("Missing window or aggregate position")
                base = locations["nominal"]
                for candidate in locations.values():
                    for role, tally in (("ship", "tp"), ("nonship", "fp")):
                        group = counts[role]
                        changes = candidate["paired_change_vs_common_nominal"][role]
                        if candidate[role + "s"] != group["common_five_positions"]:
                            raise ValueError("Changed denominators")
                        if candidate[tally] - base[tally] != changes["gain"] - changes["loss"]:
                            raise ValueError("Unbalanced paired decision changes")
                for tally in ("tp", "fp"):
                    fixed = [locations[name][tally] for name in SHIFTS | {"nominal"}]
                    if locations["maximum_five"][tally] < max(fixed) or locations["minimum_five"][tally] > min(fixed):
                        raise ValueError("Invalid union or intersection decision counts")
                paired_checks += len(locations)
    iw3 = [item["IW3"] for item in record["results"].values()]
    support_adequate = all(scope["support"]["ship"]["common_five_positions"] >= 8
                           and scope["support"]["nonship"]["common_five_positions"] >= 10 for scope in iw3)
    actual = record["fixed_shifts_with_strictly_lower_nonship_and_no_original_ship_loss_in_both_iw3"]
    if support_adequate != record["registered_support_adequate_both_iw3"] or (actual is not None) != support_adequate:
        raise ValueError("Registered IW3 support gate not enforced")
    if support_adequate:
        for arm in ARMS:
            checked = {name for name in SHIFTS if all(
                scope["arms"][arm][name]["fp"] < scope["arms"][arm]["nominal"]["fp"]
                and scope["arms"][arm][name]["paired_change_vs_common_nominal"]["ship"]["loss"] == 0
                for scope in iw3)}
            if checked != set(actual[arm]):
                raise ValueError("Shared shift result differs from checked pairing")
    if paired_checks != 112 or record["checks"]["formal_scored_water_km2"] != 0:
        raise ValueError("Unexpected number of comparisons or operational admission")
    return {"paired_result_cells_verified": paired_checks, "geographic_scopes_verified": 4,
            "ordinary_protocol_and_calibration_hashes_verified": True,
            "receipt_sha256": sha256((folder / "receipt.json").read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.folder), indent=2, sort_keys=True))
