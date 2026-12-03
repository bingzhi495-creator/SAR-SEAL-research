"""Read ordinary OCN VV product ranges in memory and report aggregate coverage and units."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from west_ocn_radial_background import audit_rvl
from west_ocn_radial_background import source


HALF_WAVELENGTH_M = 299_792_458 / 5_405_000_000 / 2
RANGE_DAYS = ("20200724", "20200910", "20200719")


def describe_residual(residual):
    return {
        "bias_m_s": float(np.mean(residual)),
        "rms_m_s": float(np.sqrt(np.mean(residual**2))),
        "p90_absolute_m_s": float(np.quantile(abs(residual), .9)),
    }


def convention(record, *, unique_centers=True):
    """Evaluate all declared conversion comparisons on the same native cells."""
    keys = ("rvlDcObs", "rvlDcGeo", "rvlDcMiss", "rvlIncidenceAngle", "rvlRadVel", "rvlDcObsStd", "rvlRadVelStd")
    values = np.stack([record[name][:, 0] for name in keys], axis=1).astype(float)
    ready = record["ready"][:, 0].copy() & np.isfinite(values).all(axis=1)
    ready &= (values[:, 3] > 0) & (values[:, 3] < 90)
    values = values[ready]
    if unique_centers:
        _, selected = np.unique(record["grid_index"][ready, 0], return_index=True)
        values = values[selected]
    if not len(values):
        return {"native_cells_checked": 0}
    obs, geo, miss, incidence, native_rvl, std_hz, std_rvl = values.T
    sin = np.sin(np.deg2rad(incidence))
    hz = {
        "observed": obs,
        "observed_minus_geometric": obs - geo,
        "observed_minus_geometric_minus_mispointing": obs - geo - miss,
        "observed_minus_geometric_plus_mispointing": obs - geo + miss,
        "observed_minus_mispointing": obs - miss,
        "observed_plus_mispointing": obs + miss,
    }
    answers = {}
    for signal, shift in hz.items():
        for axis, factor in (("los", HALF_WAVELENGTH_M), ("ground", HALF_WAVELENGTH_M / sin)):
            for unit, sign in (("positive", 1), ("negative", -1)):
                answers[f"{signal}.{axis}.{unit}"] = describe_residual(sign * shift * factor - native_rvl)
    return {
        "native_cells_checked": len(values),
        "incidence_deg_p10_p50_p90": audit_rvl.quantiles(incidence),
        "observed_minus_geometric_hz_p10_p50_p90": audit_rvl.quantiles(obs - geo),
        "radial_std_equations": {
            "los": describe_residual(std_hz * HALF_WAVELENGTH_M - std_rvl),
            "ground": describe_residual(std_hz * HALF_WAVELENGTH_M / sin - std_rvl),
        },
        "signed_velocity_equations": answers,
    }


def candidate_groups(data, project, day):
    scopes = ("full", "sub") if day in ("20200824", "20200910") else ("full",)
    inputs = {scope: audit_rvl.read_calls(data, project, day, scope) for scope in scopes}
    zone = inputs["full"][1]
    if any(entry[1] != zone for entry in inputs.values()):
        raise ValueError("Inconsistent scene projection across ordinary candidate scopes")
    centers = {
        scope: audit_rvl.center_xy(calls[calls[:, 0] >= audit_rvl.ORIGINAL_HIGH], origin)
        for scope, (calls, _, origin) in inputs.items()
    }
    return zone, centers


def sample_day(data, project, day):
    """Return candidate-aligned in-memory arrays and source receipts without object truth."""
    zone, centers = candidate_groups(data, project, day)
    return audit_rvl.sample_products(source.PRODUCTS[day], zone, centers)


def measure_day(data, project, day):
    records, receipts = sample_day(data, project, day)
    return {
        "source": receipts,
        "coverage": {scope: audit_rvl.summarize(values) for scope, values in records.items()},
        "convention_unique_native_center_cells": {scope: convention(values) for scope, values in records.items()},
    }


def write_result(path, payload):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--days", choices=source.PRODUCTS, nargs="+", default=RANGE_DAYS)
    parser.add_argument("--output", type=Path, default=HERE / "measurement.json")
    parser.add_argument("--block-kib", type=int, choices=(128, 256, 512, 1024), default=512)
    args = parser.parse_args()
    source.RANGE_BLOCK_BYTES = args.block_kib * 1024
    payload = {
        "requested_days": list(args.days),
        "days": {},
        "incomplete_days": dict.fromkeys(args.days, "pending"),
        "block_size_max_kib": args.block_kib,
        "candidate_score_cut": float(audit_rvl.ORIGINAL_HIGH),
        "ocean_cell_maximum_distance_m": audit_rvl.MAX_DIST_M,
        "offsets_m": audit_rvl.OFFSETS.tolist(),
        "half_wavelength_m": HALF_WAVELENGTH_M,
        "reference_labels_opened": False,
        "formal_confirmation_scored": False,
    }
    write_result(args.output, payload)
    with ThreadPoolExecutor(max_workers=min(3, len(args.days))) as jobs:
        futures = {jobs.submit(measure_day, args.data, args.project, day): day for day in args.days}
        for f in as_completed(futures):
            day = futures[f]
            try:
                result = f.result()
            except (ValueError, OSError) as exc:
                payload["incomplete_days"][day] = str(exc)
                print(day, str(exc), flush=True)
            else:
                payload["days"][day] = result
                del payload["incomplete_days"][day]
                full = result["coverage"]["full"]
                print(day, full["common_geophysical_center_east_north_west_south"], full["all_five_common"], flush=True)
            write_result(args.output, payload)
    return int(bool(payload["incomplete_days"]))


if __name__ == "__main__":
    raise SystemExit(main())
