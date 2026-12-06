"""Compare BA1E fixed-step and no-step orbit fits using identical controls and tests."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def load_json(path):
    body = path.read_bytes()
    return json.loads(body), {"receipt_file": path.name, "sha256": sha256(body).hexdigest()}


def alignment_controls(previous, discovery, source):
    controls = {}
    for chip, pixels in source.CALIBRATION.items():
        if chip in source.OLD_AFFINE:
            centres = [value["centre_lon_lat"] for value in previous["estimates"]
                       if value["case"] == "south" and value["chip"] == chip]
        else:
            centres = [discovery["validation_candidates"][chip][pol]["centre"] for pol in ("vv", "vh")]
        if len(centres) != 2:
            raise ValueError("Each calibration chip must have exactly two polarization estimates.")
        controls[chip] = np.asarray(pixels), np.mean(centres, axis=0)
    return controls


def fit_orbit_model(orbit, controls, engine, step):
    coordinates = np.array([xy for xy, _ in controls.values()])
    radar = np.array([engine.radar_geometry(orbit, lon_lat) for _, lon_lat in controls.values()])
    adjusted_rows = coordinates[:, 1] + step * (coordinates[:, 1] >= 1311)

    def least_squares(pixels, states):
        return np.linalg.lstsq(np.column_stack([np.ones(len(pixels)), pixels]), states, rcond=None)[0]

    range_params = least_squares(coordinates[:, 0], radar[:, 0])
    azimuth_params = least_squares(adjusted_rows, radar[:, 1])

    def project(xy, initial):
        column, row = xy
        row += step * (row >= 1311)
        return engine.physical_geolocation(orbit, (range_params @ [1, column], azimuth_params @ [1, row]), initial)

    params = {"slant_range_m_per_pixel": range_params[1], "azimuth_seconds_per_pixel": azimuth_params[1],
              "first_large_row_boundary_fixed_offset_px": step, "continuous_fitted_parameter_count": 4,
              "fitted_controls": list(controls)}
    return project, params


def match_residuals(rows, models, common_source, engine):
    result = {}
    for chip, holdout in rows.items():
        accepted = bool(holdout.get("pass_both_polarization_and_centre_check", False))
        entry = {"accepted_original_image_match": accepted, "coarse_row": holdout["coarse_row"],
                 "both_polarization_minimum_ncc": holdout.get("dual_polarization_minimum_holdout_ncc"),
                 "residual_m": {}}
        if accepted:
            centre = np.mean([holdout["held_out"][pol]["centre"] for pol in ("vv", "vh")], axis=0)
            for name, project in models.items():
                difference = project(holdout["author_upper_left_xy"], centre) - centre
                entry["residual_m"][name] = float(np.linalg.norm(difference * engine.LON_LAT_M))
            prior_result = holdout["step_adjusted_orbit_error_m"]
            if abs(entry["residual_m"]["five_control_fixed_step"] - prior_result) > 2e-5:
                raise ValueError(f"Recomputed stepped residual differs from the original receipt for {chip}.")
        result[chip] = entry
    if set(result) != set(common_source.HELDOUT):
        raise ValueError("Expected all six original held-out chips.")
    return result


def main(previous_path, directory, output):
    sys.path.insert(0, str(directory))
    import common_holdout as source
    import orbit_control_check as engine

    previous, previous_receipt = load_json(previous_path)
    discovery, discovery_receipt = load_json(directory/"orbit_control_check.json")
    common, common_receipt = load_json(directory/"common_holdout.json")
    calibration = alignment_controls(previous, discovery, source)
    if list(calibration) != common["calibration_chip_ids"] or set(calibration) & set(common["holdout_results"]):
        raise ValueError("Expected the five identical and disjoint controls.")
    orbit, orbit_receipt = engine.state_vectors()
    projections = {}
    params = {}
    for name, offset in {"five_control_no_step": 0, "five_control_fixed_step": -source.FIRST_ROW_ORIGIN_STEP_PX}.items():
        projections[name], params[name] = fit_orbit_model(orbit, calibration, engine, offset)
    measurements = match_residuals(common["holdout_results"], projections, source, engine)
    accepted = [entry["residual_m"] for entry in measurements.values() if entry["accepted_original_image_match"]]
    report = {
        "domain": "DSSDD BA1E only, model geometry residual relative to same-acquisition RTC matches",
        "same_original_reference_matches_replayed": True,
        "training_chip_ids_in_both_models": list(calibration),
        "number_of_chips_in_original_holdout": len(measurements),
        "number_of_original_valid_matches": len(accepted),
        "rejected_original_holdout_chips": sorted(chip for chip, entry in measurements.items() if not entry["accepted_original_image_match"]),
        "models": params,
        "matched_held_out_residual_summary_m": {
            name: {"minimum": min(numbers), "median": float(np.median(numbers)), "maximum": max(numbers)}
            for name in projections if (numbers := [residual[name] for residual in accepted])
        },
        "paired_residual_reductions_for_fixed_step_m": {
            chip: row["residual_m"]["five_control_no_step"] - row["residual_m"]["five_control_fixed_step"]
            for chip, row in measurements.items() if row["residual_m"]
        },
        "full_held_out_chip_results": measurements,
        "public_orbit_source_receipt": orbit_receipt,
        "ordinary_input_receipts": [previous_receipt, discovery_receipt, common_receipt],
        "new_image_bytes": 0,
        "radar_waveform_bytes": 0,
        "new_formal_rd_scoring_area_km2": 0,
    }
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("previous_masked_tiepoints", type=Path)
    cli.add_argument("shared_geometry_result_directory", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    main(args.previous_masked_tiepoints, args.shared_geometry_result_directory, args.output)
