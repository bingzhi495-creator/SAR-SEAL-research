"""Real ordinary shoreline enclosure and fixed-cut residual bound for West."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import shapely

from shore_shape import clipped_land, coast_distance, enclosure

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / folder) for folder in
                ("west_budget_recovery", "west_seed_consensus", "west_crosspol_first_mode_july")]
from analysis_july import pair_up
from early_reference import inverse_utm, utm
from replay import EXTRA, audit, scene_for

RADII = (500., 1000., 2000.)
CAPS = np.array([.25, 1., 1., 250.])
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")


def shape_for(geometry_file, east_north):
    latlon = inverse_utm(east_north, 31)
    lonlat = latlon[:, ::-1]
    lo, hi = lonlat.min(axis=0)-.10, lonlat.max(axis=0)+.10
    roi = shapely.box(*lo, *hi)
    # Metadata and candidate bounds ensure the artificial clip is far outside every test disk.
    with ZipFile(audit.ordinary(geometry_file)) as z:
        polygons, read_bytes = clipped_land(z, roi)
    land = shapely.make_valid(shapely.transform(polygons, lambda xy: utm(xy[:, 0], xy[:, 1], 31)))
    clip = shapely.transform(shapely.segmentize(roi.boundary, .001),
                             lambda xy: utm(xy[:, 0], xy[:, 1], 31))
    assert shapely.distance(shapely.points(east_north), clip).min() > max(RADII)
    return land, read_bytes


def day_inputs(data, project, day):
    path = audit.ordinary(data / "rd_local_scale_rank" / f"{day}_features.npz")
    with np.load(path, allow_pickle=False) as a:
        calls, raw, valid = (a[f"full_{k}"] for k in ("calls", "features", "valid"))
    with np.load(audit.ordinary(data / "paired_dense_teacher" / f"{day}_calls.npz"),
                 allow_pickle=False) as original:
        np.testing.assert_array_equal(original["ordinary"], calls)
    origin = audit.origin(data, day, calls)
    references = audit.references(project, data, day, origin)["full"]
    scene = scene_for(calls, references, origin)
    marks = scene.mark(calls[calls[:, 0] >= audit.ORIG_CUT])
    roles = np.array([m[1] for m in marks])
    indices = np.array([m[-1] for m in marks])
    x = np.column_stack((calls[indices, 0], raw[indices][:, (2, 4)]))
    return dict(xy=audit.points(calls[indices], origin), roles=roles, x=x, ready=valid[indices],
                ship_references=len(scene.ship_ids))


def use_day(land, entry):
    coords, roles, x, ready = (entry[k] for k in ("xy", "roles", "x", "ready"))
    shore = coast_distance(land, coords)
    typed = {}
    unadjustable = np.isin(roles, ("explicit_nonship", "unmatched"))
    for r in RADII:
        belt = abs(shore) <= r
        typed[int(r)] = dict(roles={role: int((belt & (roles == role)).sum()) for role in ROLES},
                             outside_floor=int((~belt & unadjustable).sum()))
    common = ready & np.isin(roles, ("tp", "explicit_nonship")) & (abs(shore) <= max(RADII))
    local = x[common]
    d = shore[common]
    truth = np.where(roles[common] == "tp", 2, 1)
    amplitudes = enclosure(land, coords[common], d, RADII)
    a, b = pair_up(truth, np.where(d >= 0, "water", "land"),
                   np.column_stack((local, d)), CAPS).T
    differences = amplitudes[a] - amplitudes[b]
    groups = {}
    for code, role in ((2, "ship"), (1, "explicit_nonship")):
        selected = truth == code
        part = amplitudes[selected]
        groups[role] = dict(
            supported=int(selected.sum()),
            real_departure_abs_above_point05=(abs(part) > .05).sum(axis=0).tolist(),
            median_departure=np.median(part, axis=0).tolist() if len(part) else None,
        )
    return dict(references=entry["ship_references"], roles=dict(Counter(roles)),
                fixed_cut_belts=typed, known_with_contrast=groups, matched=dict(
                    count=len(a),
                    ship_minus_nonship_median=np.median(differences, axis=0).tolist() if len(a) else None,
                    positive=(differences > 1.e-10).sum(axis=0).tolist(),
                    negative=(differences < -1.e-10).sum(axis=0).tolist(),
                    median_match_differences=np.median(abs(
                        np.column_stack((local, d))[a] - np.column_stack((local, d))[b]), axis=0).tolist()
                    if len(a) else None))


def run(data, project):
    days = {d: day_inputs(data, project, d) for d in audit.DAYS}
    geo = project / "engineering_local/gshhg-shp-2.3.7.zip"
    land, read_bytes = shape_for(geo, np.vstack([r["xy"] for r in days.values()]))
    counts = {d: use_day(land, values) for d, values in days.items()}
    assert sum(v["roles"]["tp"] for v in counts.values()) == 136
    assert sum(sum(v["roles"].get(k, 0) for k in EXTRA) for v in counts.values()) == 631
    return dict(data_days=list(days), original_score_cut=audit.ORIG_CUT,
                gshhg_level1_uncompressed_bytes_read=read_bytes,
                radii_m=RADII, same_score_near_contrast_and_shore_distance_caps=CAPS.tolist(),
                by_day=counts,
                pooled_outside_exact_known_unmatched_floor={
                    int(r): sum(v["fixed_cut_belts"][int(r)]["outside_floor"] for v in counts.values())
                    for r in RADII},
                unmatched_identity_inferred=False, formal_confirmation_scored=False, waveform_bytes_read=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    (HERE/"results.json").write_text(json.dumps(run(args.data, args.project), allow_nan=False, indent=2)
                                     + "\n", encoding="utf-8")
