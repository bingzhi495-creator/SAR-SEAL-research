"""Check strict AIS–RD linkage for the same paired image structure."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

import study


def triangle(image_points, ship_points, alarms, eligible):
    image = study.utm_positions(image_points)
    ais = study.utm_positions(ship_points)
    rd = study.utm_positions(alarms)
    ia, ir, ar = cdist(image, ais), cdist(image, rd), cdist(ais, rd)
    tested = {}
    for radius in study.RADII:
        same = study.assignments(np.where(eligible, ar, np.inf), radius)
        to_ais = study.assignments(ia, radius)
        to_rd = study.assignments(ir, radius)
        common = to_ais.keys() & to_rd.keys()
        consistent = {i for i in common if same.get(to_ais[i]) == to_rd[i]}
        tested[radius] = dict(ais_to_rd_same_group_window=len(same), paired_view_to_ais=len(to_ais),
            paired_view_to_rd=len(to_rd), paired_view_linked_to_both=len(common),
            all_same_triplet=len(consistent), wrong_ais_to_alarm_pair=len(common - consistent))
    return tested


def check(snapshot, points):
    radar = snapshot["alarms"]
    xy = [study.alarm_projection(row) for row in radar]
    references = {}
    for group, rows in snapshot["refs"].items():
        for key, start, midpoint, support, _ in rows:
            before, after, low, high = support
            lon, lat = low + (high - low) * (midpoint - before) / (after - before)
            if key in references:
                raise ValueError("Triad excludes repeated literal reference keys as preexisting archive declares zero")
            references[key] = (group, start), study.WGS.transform(lon, lat)
    positions = list(references.values())
    eligible = np.array([[key == tuple(row[1:3]) for row in radar] for key, _ in positions])
    strict = [p for _, p in positions]
    return dict(all_review_consensus=triangle([p for _, p, _ in points], strict, xy, eligible),
                both_vessel_like=triangle([p for _, p, vessel in points if vessel], strict, xy, eligible),
                formal_confirmation_scored=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("geometry", type=Path)
    cli.add_argument("local_preview_root", type=Path)
    cli.add_argument("reader_a", type=Path)
    cli.add_argument("reader_b", type=Path)
    cli.add_argument("ocean", type=Path)
    cli.add_argument("ordinary_ais", type=Path)
    args = cli.parse_args()
    points, _, _, _, fresh = study.staged_inputs(study.read(args.geometry), args.local_preview_root,
                                                  args.reader_a, args.reader_b)
    prior = study.read(study.HERE / "reader_lock.json")
    if any(prior[k] != val for k, val in fresh.items()):
        raise ValueError("The original visual reading changed")
    result = check(study.reopen_fixed_rd(args.ocean, args.ordinary_ais), points)
    base = study.read(study.HERE / "results.json")
    for trial, tag in (("all_review_consensus", "all_pairs"), ("both_vessel_like", "both_vessel_like_pairs")):
        for radius, item in result[trial].items():
            if (item["paired_view_to_ais"] != base["strict_ais_to_" + tag][str(radius)] or
                item["paired_view_to_rd"] != base["whole_alarm_pool_to_" + tag][str(radius)]):
                raise ValueError("Previous pairwise comparison did not reproduce")
    study.save(study.HERE / "triad.json", dict(protocol_sha256=study.digest(study.HERE / "TRIAD_PROTOCOL_ZH.md"),
                  original_two_way_result_sha256=study.digest(study.HERE / "results.json"), **result))
    print(result, flush=True)


if __name__ == "__main__":
    main()
