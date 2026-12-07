"""Replay fixed public native RD alarms with bounded fractional-bin locations."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PARENT = BASE / "baltic_44a7_cross_group_alarm_union"
PREV = BASE / "baltic_44a7_two_group_native_location"
FILES = ("lock.json", "positions.json", "results.json")
STATES = ("integer", "range_only", "doppler_only", "both", "opposite")
RADII = (120, 200, 240)


def peak_offsets(power):
    if power.shape != (3, 3):
        return None, None
    offsets = []
    for line in (power[:, 1], power[1, :]):
        if not np.isfinite(line).all() or min(line) <= 0 or line[1] < max(line[0], line[2]):
            offsets.append(None)
            continue
        left, center, right = np.log(line)
        curvature = left - 2 * center + right
        if curvature >= 0:
            offsets.append(None)
            continue
        delta = .5 * (left - right) / curvature
        offsets.append(float(delta) if abs(delta) <= .5 else None)
    return tuple(offsets)


def capture_power(search, neighborhoods):
    original = search["row_values"]

    def measured(detector, x, start, power, selected, native):
        before, after, report = original(detector, x, start, power, selected, native)
        base = x * native["block_shape"][1]
        for _, g, s, f, r, *_ in before:
            local = r - base
            if not 0 < local < power.shape[1] - 1:
                neighbors = np.empty((0, 0))
            else:
                neighbors = power[(f + np.arange(-1, 2)) % len(power), local-1:local+2]
            key = g, s, f, r
            previous = neighborhoods.setdefault(key, neighbors.copy())
            np.testing.assert_allclose(previous, neighbors, rtol=1.e-9, atol=1.e-12 * float(power.max()))
        return before, after, report
    return measured


def fractional_fits(row, plans, geo, product, native, cells, offsets, old_fit):
    s, f, r = row[2:5]
    old_box, old_fits = old_fit["fit_native"](row, plans, geo, product, native, s, cells)
    sample = old_fit["SAMPLES"]
    grid = np.asarray(plans[s]["grid"])[cells]
    subgrid = grid[:, None, None, :] * old_fit["STEP"] + np.stack(np.meshgrid(sample, sample), axis=-1)
    projected = subgrid.reshape(-1, 2)
    target = geo.xyz(*geo.inverse(*projected.T))
    q = native["q"]
    t = native["t"][s:s+old_fit["N"]] - q["rank"] * q["pri"]
    centered = t - t.mean()
    distance, _ = geo.two_way(product["orbit"], target, t)
    rbin = (distance[:, old_fit["N"]//2] - plans[s]["origin"]) / (geo.C / (2 * geo.FS))
    freq = (-2 * product["carrier"] / geo.C * (distance @ centered) / (centered @ centered)
            * q["pri"] + .5) * old_fit["N"]
    df, dr = (x or 0. for x in offsets)
    changes = ((0., 0.), (0., dr), (df, 0.), (df, dr), (-df, -dr))
    locations = {}
    for name, (freq_delta, range_delta) in zip(STATES, changes, strict=True):
        costs = (rbin - (r + range_delta))**2 + old_fit["wrap"]((f + freq_delta) - freq)**2
        i = int(np.argmin(costs))
        locations[name] = projected[i]
        if name == "integer":
            point, old_cost = old_fits["original_clock"][1]
            np.testing.assert_array_equal(locations[name], point)
            np.testing.assert_allclose(costs[i], old_cost, rtol=4.e-10, atol=1.e-10)
    return old_box, locations


def assess(source, domains, views, prior, search, paired, archive):
    geo, src, *_ = source[1]
    scoped = {g: (row[2], {c:row[4][c] for c in domains[g]}, row[5], row[3])
              for g, row in source.items()}
    groups, archive_proof, _ = prior["refs"](geo, src, scoped, archive)
    reference = {}
    for g, rows in groups.items():
        for key, start, t, bracket, _ in rows:
            a, b, lo, hi = bracket
            e, n = search["WGS_LOCAL"].transform(*(lo + (hi - lo) * (t - a) / (b - a)))
            reference.setdefault(key, []).append((g, start, e, n))
    assert len(reference) == 6
    report = {}
    for arm, variants in views.items():
        count = len(variants["retained_cell"])
        cases = {}
        for method, alarms in variants.items():
            assert count == len(alarms)
            array = np.full((len(reference), count), np.inf)
            for i, entries in enumerate(reference.values()):
                for g, s, e, n in entries:
                    for j, (_, gg, ss, _, _, x, y) in enumerate(alarms):
                        if (g, s) == (gg, ss):
                            array[i, j] = min(array[i, j], np.hypot(e - x, n - y))
            cases[method] = array
        scores = {}
        for radius in RADII:
            pairs = {name: paired["assignment"](d, radius) for name, d in cases.items()}
            anchor = pairs["integer"]
            scores[radius] = {}
            for name, links in pairs.items():
                shared = anchor.keys() & links.keys()
                shifts = sorted(round(float(cases[name][i, j] - cases["integer"][i, j]), 6)
                                for i, j in anchor.items() if np.isfinite(cases[name][i, j]))
                scores[radius][name] = dict(
                    matches=len(links), unassociated=count-len(links), gained_vs_integer=len(links.keys()-anchor.keys()),
                    lost_vs_integer=len(anchor.keys()-links.keys()), same_reference_same_alarm=sum(
                        links[i] == anchor[i] for i in shared),
                    integer_fixed_pair_distance_change_m=shifts,
                    associated_distances_m=sorted(round(float(cases[name][i,j]), 6) for i,j in links.items()))
        report[arm] = dict(alarms=count, by_radius=scores)
    return report, archive_proof


def run(chart, archive, out):
    parent = runpy.run_path(str(PARENT / "study.py"))
    read, save, stamp = (parent[k] for k in ("read", "save", "sha"))
    search = runpy.run_path(str(parent["G1"] / "study.py"))
    extension = runpy.run_path(str(parent["G4"] / "study.py"))
    prior = runpy.run_path(str(search["EARLIER"] / "study.py"))
    detector = runpy.run_path(str(search["OLD"]))
    paired = runpy.run_path(str(BASE / "baltic_44a7_group1_paired_identity" / "study.py"))
    location = runpy.run_path(str(BASE / "baltic_44a7_native_peak_ground_transfer" / "study.py"))
    old_fit = runpy.run_path(str(location["FIT"] / "study.py"))
    source, plans, geometry, overlap, proof = parent["plan_sources"](search, extension, prior, detector, chart)
    previous = read(PARENT / "alarms.json")["output_sha256"]
    lock = save("lock.json", dict(protocol_sha256=stamp(HERE / "PROTOCOL_ZH.md"),
        study_source_sha256=stamp(Path(__file__)), parent_alert_receipt_sha256=stamp(PARENT / "alarms.json"),
        prior_location_result_sha256=stamp(PREV / "results.json"), geometry_and_objects=proof,
        conditional_union_km2=len(geometry[1] | geometry[4])/16, locked_before_echo_and_reference=True), out)
    print("Locked historical fixed candidates and source support", flush=True)
    raw, final, seen = {}, {}, {}
    neighborhoods = {}
    original_row_globals = search["row_values"].__globals__
    with patch.dict(search, {"row_values": capture_power(search, neighborhoods)}):
        for group in parent["G"]:
            original_row_globals["G"] = group
            raw[group], final[group], seen[group] = parent["receive"](
                group, search, extension, detector, source[group], plans[group])
    variants, _ = parent["joint"](raw, final, overlap, search, detector, paired)
    rows = {arm: v["samepass_dedup"] for arm, v in variants.items()}
    for arm, alerts in rows.items():
        assert search["fingerprint"](alerts) == previous[arm]["samepass_dedup"]
    production = runpy.run_path(str(BASE / "gdansk_gdynia_native_geometry" / "measure.py"))
    geo = source[1][0]
    product, _ = prior["production_iw3"](production, geo, *production["get_production"]())
    fits = {}
    for g, (geo, _, native, _, _, origin, _) in source.items():
        domain = {k:v for plan in plans[g] for k,v in plan[1].items()}
        with patch.dict(search, {"G":g}):
            cells, support = location["proposal_groups"](search, raw[g]["original"], domain, origin)
        engine = type("NativeGeometry", (), {"C":geo.C, "FS":native["fs"], "xyz":staticmethod(geo.xyz),
                    "inverse":staticmethod(geo.inverse), "two_way":staticmethod(geo.two_way)})
        unique = {tuple(a[1:5]):a for alerts in rows.values() for a in alerts if a[1] == g}
        for key, alarm in unique.items():
            offsets = peak_offsets(neighborhoods[key])
            box, points = fractional_fits(alarm, cells, engine, product, native, support[key[1:]], offsets, old_fit)
            fitted = {"box":box} | points
            positions = {name: search["WGS_LOCAL"].transform(*geo.inverse(*xy)) for name, xy in fitted.items()}
            fits[key] = positions, offsets
            assert all(np.isfinite(pos).all() for pos in positions.values())
    outputs, summaries = {}, {}
    for arm, alerts in rows.items():
        tests = {"retained_cell": alerts}
        offsets = [fits[tuple(a[1:5])][1] for a in alerts]
        for label in ("box", *STATES):
            tests[label] = [a[:5] + tuple(fits[tuple(a[1:5])][0][label]) for a in alerts]
            assert all(b[:5] == a[:5] for a, b in zip(alerts, tests[label], strict=True))
        outputs[arm] = tests
        coords = {name: np.asarray([a[-2:] for a in candidates]) for name, candidates in tests.items()}
        moves = {name: np.linalg.norm(p - coords["integer"], axis=1) for name,p in coords.items()}
        summaries[arm] = dict(
            valid_axis_counts=dict(zip(("doppler","range"), (sum(x[i] is not None for x in offsets) for i in (0,1)))),
            valid_axis_pattern=dict(Counter(str(tuple(x is not None for x in v)) for v in offsets)),
            abs_accepted_offset_q0_q50_q100_bins={
                name: np.quantile([abs(x[i]) for x in offsets if x[i] is not None], [0,.5,1]).tolist()
                for i,name in enumerate(("doppler","range"))},
            metres_from_integer={name: dict(moved=int(np.count_nonzero(d)), min_median_max=np.quantile(d,[0,.5,1]).tolist())
                                 for name,d in moves.items()},
            position_fingerprints={name:search["fingerprint"](a) for name,a in tests.items()},
            unchanged_order_and_count=True)
    position_lock = save("positions.json", dict(source_lock=lock, input_proof=seen,
                         arms=summaries, position_binding_before_reference=True, training_updates=0), out)
    print("Fixed alarm positions sealed before AIS matching", flush=True)
    result, archive_proof = assess(source, geometry, outputs, prior, search, paired, archive)
    reference = read(PREV / "results.json")["joint"]
    assert json.loads(json.dumps(archive_proof)) == reference["official_archive"]
    for arm, test in result.items():
        for radius in RADII:
            prior_tests = reference["all_arms"][arm]["all"]["radii"][str(radius)]
            for inherited, label in (("separate", "retained_cell"), ("native_rectangle_midpoint", "box"),
                                     ("original_clock/0.0", "integer")):
                assert prior_tests[inherited]["matched"] == test["by_radius"][radius][label]["matches"]
    save("results.json", dict(position_lock=position_lock, fixed_arms=result, official_archive=archive_proof,
         historical_sparse_references=6, formal_independent_scored_area_km2=0,
         whole_sea_precision=None, whole_sea_recall=None, false_alarm_density_per_1000_km2=None), out)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ocean", type=Path)
    parser.add_argument("ais", type=Path)
    parser.add_argument("--verify", action="store_true")
    opts = parser.parse_args()
    if any((HERE / name).exists() != opts.verify for name in FILES):
        parser.error("Existing results must use --verify")
    with TemporaryDirectory(prefix="baltic_fixed_subbin_", dir=HERE.parent.parent) as directory:
        target = Path(directory)
        run(opts.ocean, opts.ais, target)
        if opts.verify:
            for name in FILES:
                assert (target / name).read_bytes() == (HERE / name).read_bytes(), name
            print("Independent real replay was byte-exact", flush=True)
        else:
            for name in FILES:
                (target / name).replace(HERE / name)


if __name__ == "__main__":
    main()
