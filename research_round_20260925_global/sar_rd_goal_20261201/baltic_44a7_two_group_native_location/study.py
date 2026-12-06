"""Transfer the fixed Finnish ground-localization rules to both Danish groups."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PARENT = ROOT / "baltic_44a7_cross_group_alarm_union"
LOCATION = ROOT / "baltic_44a7_native_peak_ground_transfer"
FILES = ("lock.json", "locations.json", "results.json")


def move_labels(calls, by_group, to_local):
    located = {}
    order = {g: iter(v) for g, v in by_group.items()}
    for row in calls:
        start, values = next(order[row[1]])
        if start != row[2]:
            raise ValueError("A new location must retain the original pulse window")
        for label, point in values.items():
            if label != "old_representative":
                located.setdefault(label, []).append(row[:5] + tuple(to_local(*point)))
    if any(next(rows, None) is not None for rows in order.values()):
        raise ValueError("Unused locations remain in the fixed group list")
    for output in located.values():
        if len(calls) != len(output):
            raise ValueError("Every fixed alarm needs a position in each branch")
    return dict(separate=calls) | located


def apply_location(search, geo, native, product, origin, plans, raw, rows, loc, fit, group):
    results, audit = {}, {}
    by_arm = {label: [row for row in variant if row[1] == group]
              for label, variant in rows.items()}
    all_domain = {k: v for plan in plans for k, v in plan[1].items()}
    with patch.dict(search, dict(G=group)):
        results, audit = loc["localize"](search, fit, geo, product, native, origin,
                                           all_domain, raw, by_arm)
    return results, audit


def run(chart, archive, output):
    parent = runpy.run_path(str(PARENT / "study.py"))
    read, save, stamp = (parent[key] for key in ("read", "save", "sha"))
    search = runpy.run_path(str(parent["G1"] / "study.py"))
    extension = runpy.run_path(str(parent["G4"] / "study.py"))
    prior = runpy.run_path(str(search["EARLIER"] / "study.py"))
    detector = runpy.run_path(str(search["OLD"]))
    paired = runpy.run_path(str(ROOT / "baltic_44a7_group1_paired_identity" / "study.py"))
    loc = runpy.run_path(str(LOCATION / "study.py"))
    fit = runpy.run_path(str(loc["FIT"] / "study.py"))
    source, plans, geometry, overlap, proof = parent["plan_sources"](search, extension, prior, detector, chart)
    lock = save("lock.json", dict(protocol_sha256=stamp(HERE / "PROTOCOL_ZH.md"),
        source_sha256=stamp(Path(__file__)), prior_union_alarms_sha256=stamp(PARENT / "alarms.json"),
        prior_group_one_location_sha256=stamp(LOCATION / "location_lock.json"),
        geometry_and_objects=proof, source_method_sha256=stamp(loc["FIT"] / "study.py"),
        conditional_union_km2=len(geometry[1] | geometry[4]) / 16, scope_lock_before_wave_and_ais=True,
        stationary_primary=loc["PRIMARY_BRANCH"]), output)
    print("Locked existing geometry and locations", flush=True)
    raw, final, seen = {}, {}, {}
    for group in parent["G"]:
        raw[group], final[group], seen[group] = parent["receive"](
            group, search, extension, detector, source[group], plans[group])
    variants, _ = parent["joint"](raw, final, overlap, search, detector, paired)
    rows = {arm: variant["samepass_dedup"] for arm, variant in variants.items()}
    published_alarms = read(PARENT / "alarms.json")["output_sha256"]
    for arm, rr in rows.items():
        if search["fingerprint"](rr) != published_alarms[arm]["samepass_dedup"]:
            raise ValueError("Frozen same-pass list changed")
    audit, fits = {}, {}
    known = read(LOCATION / "location_lock.json")["arms"]
    geo, _, native, _, _, origin, _ = source[1]
    # The union adapter intentionally discards the per-group production object.
    # Reconstruct it using the same pinned raw manifest helper; the raw orbit and
    # calibration pipeline is identical across both groups of this datatake.
    production = runpy.run_path(str(ROOT / "gdansk_gdynia_native_geometry" / "measure.py"))
    product, _ = prior["production_iw3"](production, geo, *production["get_production"]())
    # Independent re-application to the original first-group detector lists
    # verifies location geometry and precise time against the published lock.
    original_first = final[1]
    _, reproduction = apply_location(search, geo, native, product, origin, plans[1], raw[1]["original"],
                                     original_first, loc, fit, 1)
    if json.loads(json.dumps(reproduction)) != known:
        raise ValueError("Original first-group localization does not match the published algorithm")
    for group, item in source.items():
        geo, _, native, _, _, origin, _ = item
        fits[group], audit[group] = apply_location(search, geo, native, product, origin, plans[group],
                                                    raw[group]["original"], rows, loc, fit, group)
    locations = {}
    for arm, alerts in rows.items():
        located = {group: vals[arm] for group, vals in fits.items()}
        locations[arm] = move_labels(alerts, located, search["WGS_LOCAL"].transform)
    location_digest = save("locations.json", dict(lock_sha256=lock, before_ais=True,
        published_group_one_proof_reproduced=True, input_proof=seen,
        fit_details_per_group=audit, copied_detector_arms_fingerprint=published_alarms,
        preserved_peak_order=True, outputs={arm: {label: search["fingerprint"](out)
                                                  for label, out in reports.items()}
                                           for arm, reports in locations.items()}), output)
    print("Locations sealed before official sparse ship comparison", flush=True)
    underlying_refs = prior["refs"]
    captured = {}

    def read_once(geo, src, domains, archive):
        if "official" not in captured:
            captured["official"] = underlying_refs(geo, src, domains, archive)
        return captured["official"]

    with patch.dict(prior, {"refs": read_once}):
        full = parent["official"](source, geometry, locations, prior, search, paired, archive)
    base = read(PARENT / "ais.json")
    if json.loads(json.dumps(full["official_archive"])) != base["official_archive"]:
        raise ValueError("The official source cohort differs from the published run")
    for arm, cohorts in full["all_arms"].items():
        for cohort, scope in cohorts.items():
            for radius, methods in scope["radii"].items():
                expected = base["all_arms"][arm][cohort]["radii"][str(radius)]["samepass_dedup"]
                if any(methods["separate"][k] != expected[k] for k in ("matched", "unresolved_alarms")):
                    raise ValueError("The original joint-association count changed")
    by_group = {}
    for group in source:
        isolated_calls = {k: {label: [a for a in alarms if a[1] == group] for label, alarms in report.items()}
                          for k, report in locations.items()}
        def one_group(*args):
            rows, receipt, _ = captured["official"]
            return {group: rows[group]}, receipt, None
        with patch.dict(prior, {"refs": one_group}):
            by_group[group] = parent["official"](source, geometry, isolated_calls, prior, search, paired, archive)["all_arms"]
    save("results.json", dict(physical_locations_sha256=location_digest, joint=full,
        individual_group_scores=by_group, optimizer_updates=0, formal_confirmation_scored=False), output)
    for group, result in by_group.items():
        points = result["matched_gate"]["all"]["radii"][240]
        print(group, {name: int(v["matched"]) for name, v in points.items()}, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("chart", type=Path)
    parser.add_argument("ais", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE / name).exists() != args.verify for name in FILES):
        parser.error("Check whether these receipts already exist")
    if not args.verify:
        run(args.chart, args.ais, HERE)
        return
    with TemporaryDirectory(prefix="baltic_location_verify_", dir=HERE) as folder:
        dest = Path(folder)
        run(args.chart, args.ais, dest)
        hashes = {}
        for name in FILES:
            first, fresh = (p.joinpath(name).read_bytes() for p in (HERE, dest))
            if first != fresh:
                raise ValueError(f"Independent anonymous replay changed {name}")
            hashes[name] = sha256(first).hexdigest()
    (HERE / "verification.json").write_bytes(
        (json.dumps({"byte_exact": hashes, "formal_confirmation_scored": False}, indent=2) + "\n").encode()
    )


if __name__ == "__main__":
    main()

