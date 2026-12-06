"""Decompose unchanged West candidate-reference residuals using native SLC direction."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent


def projected_axis(positions, project, day, source):
    from pyproj import Transformer
    from raster import RasterGeometry

    inverse = Transformer.from_crs(32631, 4326, always_xy=True)
    forward = Transformer.from_crs(4326, 32631, always_xy=True)
    lon, lat = inverse.transform(*positions.T)
    ll = np.column_stack((lat, lon))
    product = source.read(source.ordinary(project / "later_acquisitions" / day / "reference.json"))["product"]
    directory = project / "engineering_local" / "safe_annotations" / product
    axes = np.full(positions.shape, np.nan)
    clearance = np.full(len(positions), -np.inf)
    receipts = []
    for swath in ("IW1", "IW2", "IW3"):
        path = source.ordinary(directory / f"{swath}.xml")
        raw = path.read_bytes()
        header = ET.fromstring(raw)
        actual = (header.findtext(".//adsHeader/missionId"), header.findtext(".//adsHeader/swath"),
                  header.findtext(".//adsHeader/polarisation"), int(header.findtext(".//adsHeader/absoluteOrbitNumber")))
        fields = product.split("_")
        if actual != (fields[0], swath, "VH", int(fields[7])):
            raise ValueError(f"Ordinary local swath identity changed: {day} {swath}")
        geometry = RasterGeometry(raw)
        coordinates = geometry.pixel(ll)
        dimensions = np.asarray(geometry.shape) - 1
        relative = coordinates / dimensions
        interior = np.min(np.minimum(relative, 1.-relative), axis=1)
        usable = ((coordinates[:, 0] >= 5) & (coordinates[:, 0] <= dimensions[0]-5)
                  & (coordinates[:, 1] >= 0) & (coordinates[:, 1] <= dimensions[1])
                  & (interior > clearance))
        rc = coordinates[usable]
        plus, minus = (geometry.evaluate(rc + [d, 0])[0] for d in (5., -5.))
        one, two = (np.column_stack(forward.transform(*item.T[::-1])) for item in (plus, minus))
        delta = one - two
        lengths = np.linalg.norm(delta, axis=1)
        if not (np.isfinite(lengths) & (lengths > 0)).all():
            raise ValueError("Invalid along-track finite difference")
        axes[usable] = delta / lengths[:, None]
        clearance[usable] = interior[usable]
        receipts.append({"subswath": swath, "bytes": len(raw), "sha256": sha256(raw).hexdigest()})
    return axes, receipts


def read_support(data, day, high, source):
    values, coordinates = {}, None
    for name, folder in (("stencil64", "west_pulse_mamba"), ("single256", "west_disjoint_consensus_rank")):
        path = source.ordinary(data / folder / f"{day}_features.npz")
        with np.load(path, allow_pickle=False) as bank:
            all_calls, mask = bank["full_calls"], bank["full_measured"]
        if mask.dtype != bool or mask.shape != all_calls.shape[:1]:
            raise ValueError("Malformed released support flag")
        if coordinates is None:
            coordinates = all_calls
        np.testing.assert_array_equal(all_calls, coordinates)
        np.testing.assert_array_equal(all_calls[:len(high)], high)
        values[name] = mask[:len(high)]
    if np.any(values["stencil64"] & ~values["single256"]):
        raise ValueError("Published nested support relationship changed")
    with np.load(source.ordinary(data / "coastal_working_point" / f"{day}_full_supported.npz"),
                 allow_pickle=False) as bank:
        np.testing.assert_array_equal(bank["coordinates"], coordinates[:, 1:])
        np.testing.assert_array_equal(bank["score"], coordinates[:, 0])
        shore = bank["band"][:len(high)]
    return values, shore


def find_residuals(frame, source, recurrence):
    ref_coords, reference_role = recurrence.projected_reference(frame.refs)
    points3 = np.asarray([xyz for _, xyz in frame.refs])
    nearby = cKDTree(points3).query_ball_point(source.inverse_utm(frame.locations), 200.)
    candidates = np.array([idx[0] if len(idx) == 1 else -1 for idx in nearby])
    compatible = (
        ((frame.roles == "tp") & (reference_role[candidates] == "ship"))
        | ((frame.roles == "explicit_nonship") & (reference_role[candidates] == "nonship")))
    keep = (candidates >= 0) & compatible
    residuals = np.full(frame.locations.shape, np.nan)
    residuals[keep] = frame.locations[keep] - ref_coords[candidates[keep]]
    return residuals, np.where(keep, candidates, -1)


def quantiles(x):
    return np.round(np.quantile(x, [.1, .5, .9]), 8).tolist() if len(x) else None


def group_stats(status, picked, reference_id, residual, axis):
    usable = picked & (reference_id >= 0)
    distance = np.linalg.norm(residual[usable], axis=1)
    have_axis = usable & np.isfinite(axis).all(axis=1)
    vectors, azimuth = residual[have_axis], axis[have_axis]
    cross = azimuth[:, ::-1] * [-1., 1.]
    along = np.abs(np.sum(vectors * azimuth, axis=1))
    across = np.abs(np.sum(vectors * cross, axis=1))
    return {
        "roles": dict(Counter(str(x) for x in status[picked])),
        "distinct_unique_references": len(np.unique(reference_id[usable])),
        "rows_with_unique_role_compatible_reference": int(usable.sum()),
        "rows_with_unique_role_reference_and_axis": int(have_axis.sum()),
        "distance_m_p10_p50_p90": quantiles(distance),
        "distance_le_m": {radius: int((distance <= radius).sum()) for radius in (20, 50, 100, 150)},
        "distance_over_100m": int((distance > 100).sum()),
        "abs_azimuth_m_p10_p50_p90": quantiles(along),
        "abs_orthogonal_m_p10_p50_p90": quantiles(across),
        "along_minus_orthogonal_m_p10_p50_p90": quantiles(along-across),
        "along_over_40_and_orthogonal_at_most_20": int(np.count_nonzero((along > 40) & (across <= 20))),
        "orthogonal_over_40_and_along_at_most_20": int(np.count_nonzero((across > 40) & (along <= 20))),
    }


def matched_stats(status, picked, reference_id, residual, axis, score, shore):
    ready = picked & (reference_id >= 0) & np.isfinite(axis).all(axis=1)
    ids = np.flatnonzero(ready)
    _, first = np.unique(reference_id[ids], return_index=True)
    unique = ids[np.sort(first)]
    positive = unique[status[unique] == "tp"]
    negative = unique[status[unique] == "explicit_nonship"]
    delta = np.abs(score[positive, None] - score[negative])
    allowable = (shore[positive, None] == shore[negative]) & (delta <= .5)
    row, col = linear_sum_assignment(np.where(allowable, delta, 1000.))
    selected = allowable[row, col]
    p, n = positive[row[selected]], negative[col[selected]]
    result = {"deduplicated_ship": len(positive), "deduplicated_nonship": len(negative), "matched": len(p),
              "absolute_raw_logit_gap_p10_p50_p90": quantiles(abs(score[p]-score[n]))}
    result["nonship_minus_ship_distance_m_p10_p50_p90"] = quantiles(
        np.linalg.norm(residual[n], axis=1)-np.linalg.norm(residual[p], axis=1))
    along = np.abs((residual * axis).sum(axis=1))
    across = np.abs((residual * axis[:, ::-1] * [-1, 1]).sum(axis=1))
    result["nonship_minus_ship_along_minus_orthogonal_m_p10_p50_p90"] = quantiles(
        (along-across)[n]-(along-across)[p])
    return result


def run(data, project):
    sys.path[:0] = [str(project / n) for n in ("tools_local", "power_rd_projection", "")] + [
        str(PUBLIC / name) for name in ("west_recurring_nonship_removal", "west_grd_novelty")]
    import removal

    recurrence = removal.recurrence
    source = recurrence.archive
    frames, locks = removal.original_inputs(data, project)
    recurrent = removal.paired_nonship_rows(frames)["unique_refs"]
    points = {"original_high": locks["cal_recall80"], "same_132_retrospective": removal.original_same_recall_cut(frames),
              "original_strict": locks["cal_strict"]}
    dates = {}
    for day, frame in frames.items():
        support, shore = read_support(data, day, frame.candidates, source)
        axis, annotations = projected_axis(frame.locations, project, day, source)
        residual, reference_id = find_residuals(frame, source, recurrence)
        rows = np.arange(len(frame.candidates))
        recurrent_only = np.isin(rows, recurrent[day])
        strata = {"all": np.ones(len(rows), bool), "full_stencil64": support["stencil64"],
                  "fallback_stencil64": ~support["stencil64"], "fallback_single256": ~support["single256"],
                  "published_recurrent_nonship": recurrent_only, "other": ~recurrent_only}
        measured = {}
        for name, cutoff in points.items():
            mask = frame.candidates[:, 0] >= cutoff
            measured[name] = {}
            for stratum, available in strata.items():
                picked = mask & available
                report = {"role_counts": dict(Counter(frame.roles[picked])),
                          "native_axis_rows_all_roles": int((picked & np.isfinite(axis).all(axis=1)).sum())}
                for kind in ("tp", "explicit_nonship"):
                    report[kind] = group_stats(frame.roles, picked & (frame.roles == kind), reference_id, residual, axis)
                if name == "original_high":
                    report["role_matched_by_raw_score_and_coast"] = matched_stats(
                        frame.roles, picked, reference_id, residual, axis, frame.candidates[:, 0], shore)
                measured[name][stratum] = report
        dates[day] = {"role_strata": measured, "ordinary_public_VH_SLC_annotation": annotations}
    limits = {"fallback_stencil64": 64, "fallback_single256": 18, "all": 210}
    for scope, target in limits.items():
        reported = sum(d["role_strata"]["original_high"][scope]["role_counts"].get("explicit_nonship", 0)
                       for d in dates.values())
        if reported != target:
            raise ValueError(f"Role breakdown for fixed original point changed: {scope} {reported} vs {target}")
    return {"protocol_sha256": sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            "cutoffs": points, "dates": dates, "archived_200m_role_counts_reproduced": True,
            "current_detector_changed": False, "raw_waveform_bytes_opened": 0,
            "saved_reference_or_candidate_coordinates": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = (json.dumps(run(args.data, args.project), indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    output = HERE / "results.json"
    if args.verify:
        if output.read_bytes() != result:
            raise ValueError("Independent replay disagrees")
        (HERE/"verification.json").write_text(
            json.dumps({"byte_identical_independent_replay": True, "results_sha256": sha256(result).hexdigest(),
                        "study_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}, indent=2)+"\n", encoding="utf8")
    else:
        output.write_bytes(result)


if __name__ == "__main__":
    main()
