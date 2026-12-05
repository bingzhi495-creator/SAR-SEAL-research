"""Plan water-area exposure on ordinary public Houston burst metadata before seeing alarms."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import shapely
from shapely.geometry import box, shape


HERE = Path(__file__).resolve().parent
BASIS = HERE.parent / "houston_iw_burst_area"
sys.path.insert(0, str(BASIS))
from burst_area import (CDSE_ITEM, GRD, HOUSTON_BOX, RAW, area, burst_outlines, chart,
                        focused_edge, get, polygonal, product_outline, projected)


TARGET = 2996.
STRATA = ("houston_port_bay_box", "other_water_within_2km_of_noaa_land", "offshore")
QUOTAS = {
    "area_only": (0., 0., 0.),
    "small_three_strata": (100., 100., 100.),
    "three_strata": (300., 300., 300.),
    "more_port": (500., 300., 300.),
    "three_large_strata": (500., 500., 500.),
}


def union_areas(outlines, strata):
    """Area by stratum for all subsets, cutting geometric overlap only once."""
    atoms = {}
    for i, outline in enumerate(outlines):
        left = outline
        bit = 1 << i
        for existing, part in list(atoms.items()):
            overlap = polygonal(part.intersection(outline))
            if overlap.area <= 0.:
                continue
            atoms[existing | bit] = overlap
            rest = polygonal(part.difference(outline))
            if rest.area > 0.:
                atoms[existing] = rest
            else:
                del atoms[existing]
            left = polygonal(left.difference(part))
        if left.area > 0.:
            atoms[bit] = left
    subsets = np.arange(1 << len(outlines), dtype=np.int64)
    pattern = np.array(list(atoms), dtype=np.int64)
    each = np.asarray([[part.intersection(mask).area for mask in strata] for part in atoms.values()])
    if not len(pattern):
        return np.zeros((len(subsets), len(strata)))
    return ((subsets[:, None] & pattern[None, :]) > 0) @ each


def geometries(stac, burst_path):
    if burst_path is not None:
        features = json.loads(burst_path.read_bytes())["features"]
        return {item["id"]: projected(shape(item["geometry"])) for item in features}
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(product_outline, name) for name in (GRD, RAW)]
        jobs += [pool.submit(focused_edge), pool.submit(burst_outlines, stac.bounds)]
        (grd, _), (raw, _), (edge, _), (bursts, _) = [job.result() for job in jobs]
    clip = shapely.intersection_all([projected(x) for x in (stac, grd, raw, edge)])
    return {name: projected(g).intersection(clip) for name, (g, _) in bursts.items()}


def run(water_file, burst_file):
    prior = json.loads((BASIS / "result.json").read_bytes())
    ais = json.loads((HERE.parent / "houston_ais_scene_coverage" / "results.json").read_bytes())
    stac = shape(json.loads(get(CDSE_ITEM, 80_000)[0])["geometry"])
    land, land_receipt = chart(stac.bounds, 171, "1=1")
    prior_land = prior["source"]["noaa_coastal"]["land"]
    assert land_receipt["sha256"] == prior_land["sha256"]
    water = projected(shapely.from_wkb(water_file.read_bytes()))
    port = projected(box(*HOUSTON_BOX)).intersection(water)
    near = water.difference(port).intersection(land.buffer(2000.))
    offshore = polygonal(water.difference(shapely.union_all((port, near))))
    strata = port, near, offshore
    bursts = geometries(stac, burst_file)
    expected = prior["scopes"]["nominal_common"]["by_burst"]
    physical = {}
    local_areas = {}
    assert set(bursts) == set(expected) == set(ais["per_burst"]) and len(bursts) == 27
    for name, outline in bursts.items():
        wet = polygonal(outline.intersection(water))
        previous = expected[name]["by_inset_m"]["20"]["individual_water_km2"]
        if abs(area(wet) - previous) >= .001:
            raise ValueError(f"The supplied geometries do not reproduce {name}.")
        if previous > 0.:
            physical[name] = wet
            local_areas[name] = [area(wet.intersection(g)) for g in strata]
    assert len(physical) == 14 and ais["all_bursts"]["civil"] == 259
    names = tuple(sorted(physical))
    values = union_areas([physical[k] for k in names], strata) / 1.e6
    total = values.sum(axis=1)
    assert abs(total[-1] - area(water)) < .001
    codes = np.arange(len(total))
    size = np.array([int(i).bit_count() for i in codes])
    bits = np.array([1 << j for j in range(len(names))])

    def report(mask, first_port):
        chosen = [i for i in range(len(names)) if mask & bits[i]]
        group = [names[i] for i in chosen]
        merged = shapely.union_all([physical[g] for g in group])
        np.testing.assert_allclose(values[mask], [area(merged.intersection(layer)) for layer in strata],
                                   rtol=0., atol=1.e-5)
        order, prefix = [], 0
        while chosen:
            col = 0 if first_port and not order else None
            winner = max(chosen, key=lambda j: (values[prefix | bits[j], col]
                                                if col is not None else total[prefix | bits[j]], -j))
            prefix |= bits[winner]
            order.append(dict(burst=names[winner], cumulative_nominal_km2=float(total[prefix])))
            chosen.remove(winner)
        components = {key: {label: ais["per_burst"][key][label] for label in
                            ("direct", "bilateral30", "bilateral60", "tight_union")} for key in group}
        counts = {k: [v["tight_union"][k] for v in components.values()] for k in ("civil", "civil_1kn")}
        return dict(bursts=group, aperture_count=len(group),
                    nominal_total_km2=float(total[mask]), nominal_by_stratum_km2=values[mask].tolist(),
                    excess_over_2996_km2=float(total[mask] - TARGET),
                    maximum_nominal_area_loss_fraction_before_2996=float(1. - TARGET / total[mask]),
                    order=order, prefix_ais_by_burst=components,
                    tight_ais_unique_lower_upper_from_published_counts={
                        k: [max(v), min(sum(v), ais["all_bursts"][k])] for k, v in counts.items()},
                    possible_area_if_one_burst_missing={
                        names[i]: float(total[mask ^ bits[i]]) for i in range(len(names)) if mask & bits[i]})

    choices = {}
    for policy, quota in QUOTAS.items():
        strata_admitted = (values >= np.asarray(quota)).all(axis=1)
        admissible = strata_admitted & (total > TARGET)
        acceptable = codes[admissible]
        minimum = int(size[acceptable].min())
        short = acceptable[size[acceptable] == minimum]
        optimal = int(short[np.argmax(total[short])])
        contenders = codes[strata_admitted & (size < minimum)]
        prior_best = float(total[contenders].max()) if len(contenders) else None
        survivors = []
        for mask in acceptable:
            remainder = mask ^ bits[(mask & bits) > 0]
            if admissible[remainder].all():
                survivors.append((mask, float(total[remainder].min())))
        resilient = min(survivors, key=lambda pair: (size[pair[0]], -pair[1], -total[pair[0]]), default=None)
        result = dict(minimum=report(optimal, quota[0] > 0.), quota_nominal_km2=list(quota),
                      number_at_minimum=int(len(short)), strongest_smaller_plan_with_quota_km2=prior_best)
        if resilient is not None:
            winner, worst = resilient
            result["minimum_resilient_to_losing_any_one_burst"] = report(winner, quota[0] > 0.)
            result["minimum_resilient_to_losing_any_one_burst"]["worst_remaining_total_km2"] = worst
        choices[policy] = result

    robust_three = choices["three_strata"]["minimum"]
    initial = sum(1 << names.index(b) for b in robust_three["bursts"])
    candidates = [i for i in range(len(names)) if initial & bits[i] == 0]
    fourth = max(candidates, key=lambda i: (total[initial | bits[i]], -i))
    extra = report(int(initial | bits[fourth]), True)
    extra["additional_burst"] = names[fourth]
    meta = json.loads((HERE.parent / "houston_056f_exact_grd_pair" / "receipt.json").read_bytes())["raw"]
    annotation_rows = meta["expected_annotation_records_per_pol_from_catalogue_length"]
    average = {}
    for pol in ("vv", "vh"):
        size_bytes, = [n for k, n in meta["members"].items()
                       if f"-{pol}-" in k and k.endswith(".dat") and not k.endswith(("-annot.dat", "-index.dat"))]
        average[pol] = size_bytes / annotation_rows
    return dict(stratum_order=STRATA, stratum_total_km2=[area(layer) for layer in strata],
                noaa_land_receipt=land_receipt, threshold_nominal_km2=TARGET,
                named_bursts_with_water=len(names), exhaustive_subsets=len(codes) - 1,
                nominal_km2_by_burst_and_stratum=local_areas, choices=choices,
                step_up_from_three_strata=extra,
                raw_packet_mean_bytes_illustrative_not_bounds=average,
                zero_false_rate_poisson_upper_requires_independent_verified_exposure=True,
                no_actual_raw_offsets_or_RD_area_measured=True, no_detector_output_read=True,
                formal_confirmation_scored=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("water", type=Path, help="Ordinary WGS84 WKB written by the prior chart-area audit.")
    parser.add_argument("--bursts", type=Path, help="Optional ordinary WGS84 nominal-burst GeoJSON.")
    args = parser.parse_args()
    answer = run(args.water, args.bursts)
    (HERE / "result.json").write_text(json.dumps(answer, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, row in answer["choices"].items():
        print(name, row["minimum"]["nominal_total_km2"], row["minimum"]["bursts"], flush=True)
