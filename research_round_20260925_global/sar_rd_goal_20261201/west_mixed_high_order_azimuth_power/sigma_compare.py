"""Keep focused VH power contrasts on the same DN and calibrated support."""
from pathlib import Path
import json
import runpy
import urllib.error

import numpy as np


CALIBRATION = Path(__file__).resolve().parents[1] / "west_grd_polar_contrast/calibration.py"


def compare_calibrations(dn, sigma):
    """Use only positions with a finite value in both representations."""
    if dn.shape != sigma.shape:
        raise ValueError("DN and sigma-nought must share the same sample grid")
    valid = np.isfinite(dn) & np.isfinite(sigma)
    return np.where(valid, dn, np.nan), np.where(valid, sigma, np.nan)


def calibrated_common(plan, dn):
    """Convert an already measured single-product plan without reading more pixels."""
    if len(plan.readers) != 1:
        raise ValueError("Radiometric comparison requires one product per day")
    reader = plan.readers[0]
    annotations = runpy.run_path(str(CALIBRATION))
    sigma, receipt = annotations["correct_db"](dn, plan.points, reader, reader.asset, "VH")
    common_dn, common_sigma = compare_calibrations(dn, sigma)
    return common_dn, common_sigma, receipt


def measure_sigma(scene, history, sampled, plans, audit):
    """Audit both representations on the common, calibrated measurement samples."""
    common_dn = {}
    sigma = {}
    calibration = {}
    for day, plan in plans.items():
        common_dn[day], sigma[day], calibration[day] = calibrated_common(plan, sampled[day])
    results = {
        "common_dn": audit(scene, history, common_dn),
        "common_sigma_nought": audit(scene, history, sigma),
    }
    for day in plans:
        a = results["common_dn"]["by_day"][day]
        b = results["common_sigma_nought"]["by_day"][day]
        if a["measured_anchor_by_role"] != b["measured_anchor_by_role"]:
            raise ValueError("Calibrated and DN center support differ")
        for arm in a["arms"]:
            if a["arms"][arm]["outside_common_support_by_role"] != b["arms"][arm]["outside_common_support_by_role"]:
                raise ValueError("Calibrated and DN offset-window support differ")
    calibration_bytes = sum(sum(receipt[f"{kind}_bytes"] for kind in ("annotation", "gain", "noise"))
                            for receipt in calibration.values())
    return dict(**results, calibration_receipts=calibration, calibration_network_bytes=calibration_bytes,
                additional_measurement_tile_bytes=0, official_lut_support_matched=True,
                formal_confirmation_scored=False)


def run_sigma(scene, history, sampled, plans, audit):
    """Append the documented calibration contrast to an admitted DN run."""
    folder = Path(__file__).resolve().parent
    budget = json.loads((folder / "preflight.json").read_bytes())
    metadata_limit = len(plans) * 3 * 2_500_000
    remaining = budget["effective_limit_bytes"] - budget["upper_including_replay_coherence_bytes"]
    if remaining < metadata_limit:
        result = dict(status="not_started_xml_budget", calibration_metadata_limit_bytes=metadata_limit,
                      projected_remaining_bytes=remaining, formal_confirmation_scored=False)
    else:
        try:
            result = measure_sigma(scene, history, sampled, plans, audit)
            result["status"] = "complete"
            result["calibration_metadata_limit_bytes"] = metadata_limit
            if not result["calibration_network_bytes"] <= metadata_limit:
                raise ValueError("Calibrated metadata exceeded the declared additional budget")
        except (urllib.error.URLError, ValueError, TimeoutError, OSError) as exc:
            result = dict(status="failed_calibration", failure_type=type(exc).__name__,
                          failure=str(exc), formal_confirmation_scored=False)
    (folder / "sigma_results.json").write_bytes(
        (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    print("official VH calibration comparison", result["status"], flush=True)
    return result
