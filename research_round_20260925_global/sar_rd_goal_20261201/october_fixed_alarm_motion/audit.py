"""Attribute error on the same locked alarms, with delayed historical reference access."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SOURCE = PUBLIC / "october_corrected_split_ranking"
ARMS = ("contrast_all85", "contrast_four_power_mean", "sea_background_all85",
        "sea_background_four_power_mean")
BUDGETS = (13, 56, 280)
RADII = (120, 200, 240)
OUTPUTS = ("lock.json", "results.json")


def edge_distances(points, positions):
    distances = np.full(len(points), np.inf)
    for burst, xy in positions.items():
        indices = np.flatnonzero(points[:, 0] == burst)
        distances[indices] = np.linalg.norm(points[indices, 1:] - xy, axis=1)
    return distances


def edge_masks(points, reference, radius):
    return {key: edge_distances(points, sites) <= radius for key, sites in reference.items()}


def pair_tracks(points, reference, radius):
    """One alarm per known hull, maximizing cardinality then minimizing total distance."""
    keys = sorted(reference)
    n, m = len(keys), len(points)
    penalty = n + 1
    layout = np.full((n, m + n), 2. * penalty)
    layout[:, m:] = penalty
    for i, key in enumerate(keys):
        distances = edge_distances(points, reference[key])
        eligible = distances <= radius
        layout[i, :m][eligible] = distances[eligible] / radius
    rows, columns = linear_sum_assignment(layout)
    pairs = {keys[i]: j for i, j in zip(rows, columns) if j < m}
    graph = csr_matrix(layout[:, :m] <= 1)
    cardinality = np.count_nonzero(maximum_bipartite_matching(graph, perm_type="column") >= 0)
    if len(pairs) != cardinality:
        raise ValueError("Pair assignment cardinality disagrees with the graph")
    return pairs


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def compare_external(project, data, radar, work):
    from pyproj import Transformer
    from shapely.geometry import Point

    sys.path.insert(0, str(PUBLIC / "october_motion_diagnostic"))
    from diagnose import local_vector
    from physical import make_site, slope, summary
    from score import collect, read_instrument, references

    domains, clocks, _, orbit, carrier, arms, _ = radar
    lock_hash = digest(work / "lock.json")
    inst = read_instrument(data / "october_focus_reference/private/matched_bursts.geojson", domains.keys())
    observed, crc, rows = collect(data / "independent_pass_inventory/catalog_cache/aisdk-2024-10-26.zip",
                                  [t for _, t in inst.values()])
    wgs = Transformer.from_crs(4326, 3035, always_xy=True).transform
    ground, cohort = references(observed, inst, domains, wgs)
    earlier = read(SOURCE / "results.json")
    if (cohort != earlier["cohort"] or crc != earlier["crc32"] or rows != earlier["reference_rows"]
            or len(ground) != 14):
        raise ValueError("Historical reference differs from the exact earlier cohort")
    sites = {}
    for key, positions in sorted(ground.items()):
        sites[key] = {}
        for burst, xy in sorted(positions.items()):
            t = inst[burst][1]
            detail, status = slope(observed[key], t)
            if status != "valid":
                raise ValueError("Missing an originally valid reference velocity")
            sites[key][burst] = make_site(burst, t, xy, detail[0], orbit, clocks[burst], carrier)

    actual, reverse = {}, {}
    offsets = {k: {} for k in range(1, len(sites))}
    ordered = list(sites)
    for i, (key, at_burst) in enumerate(sites.items()):
        actual[key] = {g: s.project_delta(s.delta(s.en)) for g, s in at_burst.items()}
        reverse[key] = {g: s.project_delta(s.delta(-s.en)) for g, s in at_burst.items()}
        for offset, target in offsets.items():
            donor = sites[ordered[(i + offset) % len(sites)]].values()
            target[key] = {}
            for g, s in at_burst.items():
                velocity = min(donor, key=lambda q: (abs(s.utc - q.utc), q.group)).en
                target[key][g] = s.project_delta(s.delta(velocity))
    outside = lambda states: sum(not domains[g].covers(Point(*p))
                                 for row in states.values() for g, p in row.items())

    outcomes = {}
    for arm in ARMS:
        points = arms[arm]
        controls = {}
        for cap in BUDGETS:
            alarms = points[:cap]
            controls[str(cap)] = {}
            for radius in RADII:
                base = {name: len(pair_tracks(alarms, model, radius))
                        for name, model in (("ground", ground), ("apparent", actual),
                                            ("reverse", reverse))}
                for name in ("ground", "apparent"):
                    want = earlier["working_points"][arm][str(cap)]["matches"][name][str(radius)]
                    if base[name] != want:
                        raise ValueError("The previously verified fixed-list association changed")
                shuffled = [len(pair_tracks(alarms, model, radius)) for model in offsets.values()]
                controls[str(cap)][str(radius)] = {**base, "permuted_counts": shuffled,
                    "permuted_summary": summary(shuffled), "permuted_ties_or_larger": sum(v >= base["apparent"] for v in shuffled)}

        main = points[:56]
        fixed = pair_tracks(main, actual, 120.)
        metrics = {k: [] for k in ("ground_distance_m", "apparent_distance_m", "ground_tangent_abs_m",
                                    "apparent_tangent_abs_m", "ground_normal_abs_m", "apparent_normal_abs_m")}
        stayed = {str(d): 0 for d in RADII}
        for key, index in fixed.items():
            burst, *xy = main[index]
            site = sites[key][burst]
            fixed_xy = np.array(xy)
            normal = site.jac[0] / np.linalg.norm(site.jac[0])
            tangent = np.array([-normal[1], normal[0]])
            ground_en = local_vector(site, fixed_xy)
            apparent_en = ground_en - local_vector(site, actual[key][burst])
            gd = float(np.linalg.norm(fixed_xy - ground[key][burst]))
            ad = float(np.linalg.norm(fixed_xy - actual[key][burst]))
            for k, v in (("ground_distance_m", gd), ("apparent_distance_m", ad),
                         ("ground_tangent_abs_m", abs(ground_en @ tangent)),
                         ("apparent_tangent_abs_m", abs(apparent_en @ tangent)),
                         ("ground_normal_abs_m", abs(ground_en @ normal)),
                         ("apparent_normal_abs_m", abs(apparent_en @ normal))):
                metrics[k].append(v)
            for distance in RADII:
                stayed[str(distance)] += gd <= distance
        if stayed["120"] > controls["56"]["120"]["ground"]:
            raise ValueError("Fixed paired ground subset exceeded maximal ground match")
        remaining = {k: p for k, p in actual.items() if k not in fixed}
        candidate_edges = edge_masks(points, remaining, 120.)
        admissions = {str(n): sum(bool(mask[:n].any()) for mask in candidate_edges.values())
                      for n in (56, 280)}
        admissions["all"] = sum(bool(mask.any()) for mask in candidate_edges.values())
        outcomes[arm] = dict(working_points=controls,
            fixed_120m_apparent_pair_56=dict(matched=len(fixed), same_pair_ground_within_m=stayed,
                metrics={name: summary(x) for name, x in metrics.items()}),
            unmatched_at_56_with_any_apparent_candidate_120m=admissions,
            apparent_full_pool_matches_120m=len(pair_tracks(points, actual, 120.)),
            ground_full_pool_matches_120m=len(pair_tracks(points, ground, 120.)))
    if digest(work / "lock.json") != lock_hash:
        raise ValueError("Frozen positions or plan changed during scoring")
    save(work / "results.json", dict(lock_sha256=lock_hash, cohort=cohort, references=len(ground),
        crc32=crc, reference_rows=rows, results=outcomes,
        contacts_predicted_outside_searched_domain=dict(actual=outside(actual), reverse=outside(reverse),
                                                       permutations=[outside(r) for r in offsets.values()]),
        formal_confirmation_scored=False, whole_sea_precision=None, whole_sea_false_alarm_density=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    project, data = args.project.resolve(), args.data.resolve()
    if not args.verify and any((HERE / name).exists() for name in OUTPUTS):
        raise FileExistsError("Original audit receipt already exists")
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    os.environ["SAR_RD_DATA_ROOT"] = str(data)
    sys.path[:0] = [str(SOURCE), str(project / "denmark_rd_blind_search")]
    from split_rank import build, fingerprint

    with TemporaryDirectory(prefix="october_fixed_alarm_motion_", dir=data) as temporary:
        work = Path(temporary)
        radar = build(project, data, work)
        radar_path = work / "lock.json"
        if radar_path.read_bytes() != (SOURCE / "lock.json").read_bytes():
            raise ValueError("The previously published radar-only lock did not reproduce")
        radar_hash = digest(radar_path)
        save(radar_path, dict(protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"),
            scoring_code_sha256=digest(HERE / "audit.py"), radar_source_lock_sha256=radar_hash,
            fixed_arms=list(ARMS), candidates_sha256=fingerprint({k: radar[-2][k] for k in ARMS}),
            fixed_budgets=list(BUDGETS), radii_m=list(RADII), had_opened_reference=False))
        print("Identical radar lock verified. Fixed-list controls locked before historical AIS.", flush=True)
        compare_external(project, data, radar, work)
        if args.verify:
            receipt = {}
            for name in OUTPUTS:
                if (HERE / name).read_bytes() != (work / name).read_bytes():
                    raise ValueError(f"Independent replay differs for {name}")
                receipt[name] = digest(work / name)
            save(HERE / "verification.json", dict(byte_exact=receipt, formal_confirmation_scored=False))
        else:
            for name in OUTPUTS:
                (work / name).replace(HERE / name)


if __name__ == "__main__":
    main()
