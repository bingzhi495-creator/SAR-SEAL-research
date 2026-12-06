"""Independently check completed public West Africa aggregate scoring and read receipts."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXTRA = ("explicit_nonship", "unmatched", "duplicate")
ROLES = ("tp", *EXTRA, "ignored")
ARMS = ("same", "same_rotated", "opposite", "opposite_rotated", "cross", "cross_rotated",
        "same_or_opposite", "same_or_opposite_rotated")
MODES = {"hard_diagnostic_veto": "hard_candidate_by_original_role",
         "bounded_linear_demotion": "original_roles_below_cut_after_demotion"}
MIB = 1 << 20


def require(condition, location):
    if not condition:
        raise ValueError(location)


def count(value, location):
    require(type(value) is int and value >= 0, f"{location}: expected a nonnegative integer")
    return value


def role_table(value, location):
    require(not set(value) - set(ROLES), f"{location}: unknown scoring role")
    return Counter({k: count(value.get(k, 0), f"{location}/{k}") for k in ROLES})


def point_totals(point, days, n, area, cut, name):
    require(set(point["days"]) == set(days), f"{name}: acquisition dates")
    rows = {d: role_table(row, f"{name}/{d}") for d, row in point["days"].items()}
    totals = sum(rows.values(), Counter())
    require(totals == role_table(point["breakdown"], name), f"{name}: pooled roles")
    ships = totals["tp"]
    extra = sum(totals[k] for k in EXTRA)
    require((point["tp"], point["fp"], point["threshold"]) == (ships, extra, cut), f"{name}: threshold, TP or FP")
    require(ships <= n, f"{name}: more TP than references")
    precision = ships / (ships + extra) if ships + extra else None
    require(point["precision"] is None if precision is None else isclose(point["precision"], precision), f"{name}: precision")
    require(isclose(point["recall"], ships / n), f"{name}: recall")
    require(isclose(point["extra_per_1000_km2"], 1000 * extra / area), f"{name}: area rate")
    accepted = 5 * ships >= 4 * n and ships >= 9 * extra and 1000 * extra <= area
    require(point["accepted"] is accepted, f"{name}: acceptance rule")
    return rows, {"tp": ships, "fp": extra, "accepted": accepted}


def verify_scores(base, result):
    scope = base["phases"]["historical"]
    days = tuple(scope["by_day"])
    n = count(scope["reference_ships"], "reference denominator")
    area, cut = scope["area_km2"], scope["locked_cut"]
    require(n > 0 and area > 0, "positive reference denominator and area")
    require(result["baseline"] == scope["baseline"], "historical baseline changed")
    require(base["formal_confirmation_scored"] is False and base["historical_only"] is True,
            "baseline eligibility")
    require(result["formal_confirmation_scored"] is False and result["prior_review_of_late_days"] is True
            and result["july_lock_for_new_method"] is False and result["diagnostics_only"] is True
            and result["changed_detection_rules"] is False and result["no_optical_input"] is True,
            "retrospective measurement eligibility")
    require(result["minimum_history_contrast_db"] == 8 and result["common_support_fraction"] == .9,
            "history contrast or support changed")
    require(set(result["by_day"]) == set(days) == set(result["measured_pair_coverage"]), "day ledger coverage")
    baseline, base_summary = point_totals(result["baseline"], days, n, area, cut, "baseline")
    charged_outside = Counter()
    support_count = Counter()
    removals = {mode: {} for mode in MODES}
    for day in days:
        previous = baseline[day]
        row = result["by_day"][day]
        scope_day = scope["by_day"][day]
        name = f"support/{day}"
        require(role_table(scope_day["counts"], name) == previous
                and scope_day["unique_alerts"] == sum(previous.values()), f"{name}: exact baseline alerts")
        inside = role_table(row["common_support"], name)
        outside = role_table(row["outside_common_support"], name)
        require(inside + outside == previous, f"{name}: roles do not partition the baseline")
        charged_outside.update(outside)
        support_count.update(inside)
        coverage = result["measured_pair_coverage"][day]
        initial, requested, added, complete = (count(coverage[k], f"{name}/{k}") for k in
            ("common_before_fallback", "requested_fallback", "added_fallback", "complete_after_fallback"))
        require(initial + added == complete == sum(inside.values()) and added <= requested
                and initial + requested <= sum(previous.values()), f"{name}: fallback closure")
        disjoint = row["geometric_disjoint_180_by_role"]
        require(set(disjoint) == {"same", "opposite", "cross"}, f"{name}: rotation branches")
        for arm, strata in disjoint.items():
            require(all(x <= inside[k] for k, x in role_table(strata, name).items()),
                    f"{name}/{arm}: disjoint support exceeds common support")
        require(set(row["arms"]) == set(ARMS), f"{name}: comparison arms")
        for mode, field in MODES.items():
            removals[mode][day] = {arm: role_table(val[field], f"{name}/{arm}/{mode}")
                                     for arm, val in row["arms"].items()}
        for arm in ARMS:
            hard = removals["hard_diagnostic_veto"][day][arm]
            soft = removals["bounded_linear_demotion"][day][arm]
            require(all(soft[k] <= hard[k] <= inside[k] for k in ROLES),
                    f"{name}/{arm}: removed candidate outside its eligibility")
        for name, grouped in (("same_or_opposite", "opposite"), ("same_or_opposite_rotated", "opposite_rotated")):
            for mode in MODES:
                data = removals[mode][day]
                require(all(max(data["same"][k], data[grouped][k]) <= data[name][k]
                            <= data["same"][k] + data[grouped][k] for k in ROLES),
                        f"{day}/{mode}/{name}: combined arm")
    require(result["outside_common_support_original_extra_roles"] == {k: charged_outside[k] for k in EXTRA},
            "pooled support outside")
    checked = {}
    for mode in MODES:
        require(set(result[mode]) == set(ARMS), f"{mode}: comparison arms")
        checked[mode] = {}
        for arm, outcome in result[mode].items():
            name = f"{mode}/{arm}"
            rows, point = point_totals(outcome["point"], days, n, area, cut, name)
            require(set(outcome["true_ship_identities"]) == set(days), f"{name}: identity days")
            identities = Counter()
            for day, now in rows.items():
                old = baseline[day]
                removed = removals[mode][day][arm]
                refs = outcome["true_ship_identities"][day]
                require(set(refs) == {"gained", "lost"}, f"{name}/{day}: identity fields")
                lost, gained = (count(refs[k], f"{name}/{day}/{k}") for k in ("lost", "gained"))
                require(lost <= old["tp"] and gained <= now["tp"] and now["tp"] - old["tp"] == gained - lost,
                        f"{name}/{day}: true-ship identity change does not equal score change")
                require(sum(now.values()) + sum(removed.values()) == sum(old.values()),
                        f"{name}/{day}: number of alerts after intervention")
                for k in ("explicit_nonship", "unmatched", "ignored"):
                    require(now[k] + removed[k] == old[k], f"{name}/{day}/{k}: stable role")
                require(sum(table["tp"] + table["duplicate"] for table in (now, removed))
                        == old["tp"] + old["duplicate"], f"{name}/{day}: reference-adjacent role pool")
                identities.update(refs)
            checked[mode][arm] = {**point, "gained": identities["gained"], "lost": identities["lost"]}
    return dict(baseline=base_summary, common_support=dict(support_count), checked_modes=checked,
                reference_ships=n, area_km2=area, area_budget_max=int(area // 1000), minimum_tp=(4*n+4)//5)


def verify_read(record, prior):
    require(record["status"] == "measured_registered_tiles" and record["caches_written"] is False
            and record["formal_confirmation_scored"] is False, "read receipt completion or scope")
    cap = record["total_cap_bytes"]
    require(cap == 550 * MIB and record["inherited_public_coherence_bytes"] == prior, "registered cap or prior bytes")
    views = set()
    products = []
    planned_network_bytes = prior
    for item in record["reader_plans_and_receipts"]:
        name = item["view"]
        require(name not in views, f"{name}: duplicate range view")
        views.add(name)
        plan = item["plan"]
        require(plan["fits"] is True and plan["per_asset_cap"] == 160*MIB, f"{name}: plan cap")
        require(plan["exact_network_upper_bytes"] == plan["expected_range_bytes"] + plan["metadata_network_bytes"]
                <= plan["total_cap"] <= cap, f"{name}: metadata and tile budget")
        planned_network_bytes += plan["exact_network_upper_bytes"]
        n = count(plan["total_points"], f"{name}/total_points")
        assets, reads = plan["assets"], item["reads"]
        require(len(assets) == len(reads) > 0, f"{name}: unmatched allocation")
        require(len({asset["product"] for asset in assets}) == len(assets), f"{name}: duplicated source product")
        require(sum(asset["missing_declared_bytes"] for asset in assets) == plan["expected_range_bytes"]
                and sum(r["metadata_network_bytes"] for r in reads) == plan["metadata_network_bytes"],
                f"{name}: source budget")
        require(sum(r["added_finite_points"] for r in reads) <= plan["union_geometric_points"] <= n,
                f"{name}: finite points after mosaicking")
        for asset, read in zip(assets, reads, strict=True):
            place = f"{name}/{asset['product']}"
            common = ("product", "date", "relative_orbit", "flight_direction", "required_tiles", "local_tiles",
                      "empty_declared_tiles", "missing_tiles", "missing_declared_bytes", "range_sha256", "geometric_points")
            require(all(asset[k] == read[k] for k in common), f"{place}: read differs from plan")
            for k in ("required_tiles", "local_tiles", "empty_declared_tiles", "missing_tiles", "network_tiles",
                      "network_failures", "unrequested_missing_tiles", "missing_declared_bytes", "requested_tile_bytes",
                      "metadata_network_bytes", "network_bytes"):
                count(read[k], f"{place}/{k}")
            require(read["required_tiles"] == read["local_tiles"] + read["empty_declared_tiles"] + read["missing_tiles"],
                    f"{place}: required tile classes")
            require(read["unrequested_missing_tiles"] == 0
                    and read["missing_tiles"] == read["network_tiles"] + read["network_failures"],
                    f"{place}: requested network tiles")
            maximum = read["metadata_network_bytes"] + read["requested_tile_bytes"]
            require(read["requested_tile_bytes"] == read["missing_declared_bytes"]
                    and read["metadata_network_bytes"] <= read["network_bytes"] <= maximum <= plan["per_asset_cap"],
                    f"{place}: actual network response body")
            if not read["network_failures"]:
                require(read["network_bytes"] == maximum, f"{place}: successful bodies must match planned bytes")
            require(read["total_points"] == n and read["geometric_points"] == read["outer_image_eligible_points"]
                    == read["halo_geometric_points"] <= n, f"{place}: geometry counts")
            require(read["halo_geometric_points"] == read["guard1_geometric_points"] + read["seam_only_points"]
                    and (0 <= read["guard3_geometric_points"] <= read["guard1_geometric_points"]),
                    f"{place}: geometric seam and guard counts")
            require(read["seam_only_points"] == sum(read[k] for k in ("seam_valid", "seam_missing_payload",
                    "seam_center_nodata", "seam_neighbor_nodata")), f"{place}: seam point classes")
            require(read["guard1_geometric_points"] == read["guard1_finite_points"]
                    + read["same_tile_missing_payload"] + read["same_tile_center_nodata"],
                    f"{place}: same tile point classes")
            require(read["finite_points"] == read["halo_finite_points"] == read["guard1_finite_points"] + read["seam_valid"]
                    == read["added_finite_points"] + read["overlap_finite_points"], f"{place}: finite point classes")
            require(read["halo_only_tiles"] <= read["required_tiles"]
                    and 0 <= read["guard3_finite_points"] <= min(read["guard1_finite_points"], read["guard3_geometric_points"]),
                    f"{place}: halo and guard subset")
            products.append(read)
    completed_before_batch = prior
    all_views = record["reader_plans_and_receipts"]
    batches = ([v for v in all_views if "_fallback_" not in v["view"]],
               [v for v in all_views if "_fallback_" in v["view"]])
    batch_upper_totals = []
    for batch in filter(None, batches):
        metadata_before_group = 0
        planned_batch = sum(item["plan"]["exact_network_upper_bytes"] for item in batch)
        require(completed_before_batch + planned_batch <= cap, "all concurrent tile plans must fit remaining cap")
        batch_upper_totals.append(completed_before_batch + planned_batch)
        for item in batch:
            require(item["plan"]["total_cap"] == cap - completed_before_batch - metadata_before_group,
                    f"{item['view']}: exact remaining budget at plan open")
            metadata_before_group += item["plan"]["metadata_network_bytes"]
        completed_before_batch += sum(r["network_bytes"] for item in batch for r in item["reads"])
    counted = prior + sum(r["network_bytes"] for r in products)
    require(completed_before_batch == counted, "batch/read accounted bytes")
    require(counted == record["accounted_public_bytes"] <= cap, "recalculated cumulative public bytes")
    return dict(cap_bytes=cap, planned_network_upper_bytes=planned_network_bytes, accounted_public_bytes=counted,
                inherited_public_coherence_bytes=prior, batch_cumulative_upper_bytes=batch_upper_totals,
                views=len(views), source_receipts=len(products),
                metadata_bytes=sum(r["metadata_network_bytes"] for r in products),
                acquired_tile_bytes=sum(r["network_bytes"]-r["metadata_network_bytes"] for r in products),
                tile_classes={k: sum(r[k] for r in products) for k in
                    ("required_tiles", "empty_declared_tiles", "local_tiles", "network_tiles", "network_failures")})


def verify_read_scope(scope, result, records):
    per_day = scope["by_day"]
    require(set(per_day) == {"20200824", "20200910"}, "historical measurement dates")
    view_points = {x["view"]: x["plan"]["total_points"] for x in records}
    view_days = {}
    for row in records:
        view = row["view"]
        assets = row["plan"]["assets"]
        dates = {asset["date"] for asset in assets}
        tracks = {asset["relative_orbit"] for asset in assets}
        directions = {asset["flight_direction"] for asset in assets}
        require(len(dates) == len(tracks) == len(directions) == 1, f"{view}: one same-acquisition mosaic")
        date, track, direction = next(iter(dates)), next(iter(tracks)), next(iter(directions))
        view_days[view] = date
        if view.startswith("ascending_"):
            expected_track, expected_direction = 103, "ASCENDING"
        else:
            day = view.split("_", 1)[0]
            if "_fallback_" in view:
                expected_track, expected_direction = (30 if day == "20200824" else 1), "ASCENDING"
            else:
                expected_track, expected_direction = (22 if day == "20200824" else 95), "DESCENDING"
        require((track, direction) == (expected_track, expected_direction), f"{view}: relative orbit and direction")
        if view.endswith("_current"):
            require(date == view.split("_", 1)[0], f"{view}: exact current date")
        else:
            require(date < "20200719", f"{view}: history before July 19")
    historical_pairs = [(f"{day}_down1", f"{day}_down2") for day in per_day]
    historical_pairs += [(name, name[:-1] + "2") for name in view_days
                         if (name.startswith("ascending_") or "_fallback_" in name) and name.endswith("_1")]
    for first, second in historical_pairs:
        if first in view_days or second in view_days:
            require(first in view_days and second in view_days and view_days[first] < view_days[second],
                    f"{first}: strict ordering of the two historical acquisitions")
    fits_new_only = all(v["old_scope"]["reused_profiles"] == 0 for v in per_day.values())
    if not fits_new_only:
        return {"geometry_points_crosscheck": "mixed_reuse_no_aggregate_new_key_count"}
    expected = {}
    for day, data in per_day.items():
        for key in ("current", "down1", "down2"):
            expected[f"{day}_{key}"] = data["unique_alerts"] * 269
        amount = result["measured_pair_coverage"][day]["requested_fallback"]
        if amount:
            track = 30 if day == "20200824" else 1
            for visit in (1, 2):
                expected[f"{day}_fallback_{track}_{visit}"] = amount * 269
    limits = [v["unique_alerts"] * 269 for v in per_day.values()]
    primary = view_points.get("ascending_103_1")
    require(type(primary) is int and max(limits) <= primary <= sum(limits) and primary % 269 == 0,
            "primary ascending pair unique point count")
    expected.update(ascending_103_1=primary, ascending_103_2=primary)
    require(view_points == expected, "registered read views and window counts do not match the replay cohorts")
    return dict(geometry_points_crosscheck="all_registered_views", primary_unique_alert_centers=primary // 269)

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input-directory", type=Path, default=HERE)
    parser.add_argument("--write", type=Path, help="Optional path for the verification JSON")
    args = parser.parse_args()
    names = ("baseline.json", "results.json", "read_budget.json")
    paths = [args.input_directory / name for name in names]
    if not all(path.is_file() for path in paths):
        parser.exit(0, "Verification pending: completed baseline, measurement, and budget receipts are required.\n")
    raw = [path.read_bytes() for path in paths]
    base, result, reads = map(json.loads, raw)
    checks = verify_scores(base, result)
    scope = base["phases"]["historical"]
    budget = verify_read(reads, scope["coherence_public_bytes"])
    budget.update(verify_read_scope(scope, result, reads["reader_plans_and_receipts"]))
    output = json.dumps(dict(verified=True, source_sha256=dict(zip(names, map(lambda b: sha256(b).hexdigest(), raw))),
                             **checks, network=budget, formal_confirmation_scored=False), indent=2, sort_keys=True) + "\n"
    if args.write:
        if args.write.resolve() in (path.resolve() for path in paths):
            parser.error("--write must not overwrite an input receipt")
        args.write.write_text(output, encoding="utf-8", newline="\n")
    print(output, end="")


if __name__ == "__main__":
    main()
