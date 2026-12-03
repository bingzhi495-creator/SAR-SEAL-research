"""Replay the fixed VH guard on three ordinary early-date training rosters."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

from affine import Affine
import numpy as np
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("20200511", "20200514", "20200706")
ROSTERS = "early_native_candidate_pool"


def read_json(path):
    return json.loads(path.read_bytes())


def label_counts(labels):
    return {"ship": int(labels.sum()), "explicit_nonship": int((~labels).sum())}


def admit(project, data):
    project, data = Path(project).resolve(), Path(data).resolve()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(PUBLIC / name) for name in (
        ROSTERS, "west_short_vh_guard_iq_prediction", "west_nested_rd_observability"
    )]
    import build
    import guard_iq
    import measure as radar

    geometry = SimpleNamespace(scan=SimpleNamespace(
        geolibs=lambda: (Affine, Transformer, None, None, shape, transform, None)
    ))
    readout = SimpleNamespace(native=SimpleNamespace(radar=radar))
    records, arrays = {}, []
    for day in DAYS:
        prior = read_json(PUBLIC / ROSTERS / f"admission_{day}.json")
        with np.load(data / ROSTERS / f"{day}_train.npz", allow_pickle=False) as bank:
            calls, labels = bank["calls"].astype(np.float64), bank["is_ship"]
        if (labels.ndim != 1 or labels.dtype != np.bool_ or calls.shape != (len(labels), 3)
                or not np.isfinite(calls).all() or not np.equal(calls[:, 1:], np.rint(calls[:, 1:])).all()
                or len(np.unique(calls[:, 1:], axis=0)) != len(calls)
                or label_counts(labels) != prior["admitted_roles"]
                or prior["model_previously_saw_other_blocks_on_same_acquisition"]):
            raise ValueError(f"The ordinary candidate roster failed validation for {day}")

        geo_dir, _ = build.folders(project, day)
        selection = read_json(geo_dir / "private/selection.json")
        signal, _, _, _, grid, _, forward, inverse = build.location(project, day, geometry)
        epsg = forward.target_crs.to_epsg()
        if epsg is None or not 32601 <= epsg <= 32660:
            raise ValueError(f"The unchanged VH guard requires northern UTM for {day}")
        zone = epsg - 32600
        centers = grid * Affine.scale(2)
        xy = np.column_stack(centers * (calls[:, 2] + .5, calls[:, 1] + .5))
        lon, lat = inverse.transform(*xy.T)
        np.testing.assert_allclose(
            guard_iq.utm(lon, lat, zone), xy, rtol=0., atol=.02, err_msg=day
        )

        native = signal / "native"
        pattern = re.compile(radar.PATTERN.pattern.replace("(s1a)", "(s1[ab])"))
        found = set()
        for path in sorted(native.glob("*-vh-*-VD_*_rescaled.npy")):
            match = pattern.fullmatch(path.name)
            if match is None:
                raise ValueError(f"Unexpected ordinary VH chip name for {day}")
            key = match[7]
            if key in found or not path.with_name(f"DB_OPENSAR_VD_{key}.xml").is_file():
                raise ValueError(f"The ordinary VH header inventory is inconsistent for {day}")
            found.add(key)
        if not found or found != set(selection["chart_ids"]) or found != set(read_json(signal / "native_shapes.json")):
            raise ValueError(f"The ordinary VH chip inventory is incomplete for {day}")

        features = guard_iq.measure_at(
            readout, native, day, xy, lon, lat, zone, expected_product=selection["product"]
        )
        finite = np.isfinite(features)
        valid = finite.all(axis=1)
        if not np.array_equal(finite.any(axis=1), valid) or not np.isnan(features[~valid]).all():
            raise ValueError(f"The unchanged VH guard returned inconsistent support for {day}")
        records[day] = {
            "acquisition_product": selection["product"],
            "ordinary_vh_chips": len(found),
            "utm_epsg": epsg,
            "roster": label_counts(labels),
            "complete_vh_guard": label_counts(labels[valid]),
            "unavailable_vh_guard": label_counts(labels[~valid]),
        }
        arrays.append((np.full(len(labels), day, dtype="U8"), calls, labels, features))
        print(day, records[day]["complete_vh_guard"], f"of {len(labels)}", flush=True)

    days, calls, labels, features = (np.concatenate(field) for field in zip(*arrays, strict=True))
    valid = np.isfinite(features).all(axis=1)
    report = {
        "dates": records,
        "combined": {
            "roster": label_counts(labels),
            "complete_vh_guard": label_counts(labels[valid]),
            "unavailable_vh_guard": label_counts(labels[~valid]),
        },
        "feature_order": list(guard_iq.ARMS[1:]),
        "window": {"native_pulses": 64, "native_range_columns": 17},
        "processing": {
            "polarization": "VH",
            "candidate_grid_m": 20,
            "candidate_grid_and_water_mask": "early_native_candidate_pool/build.location, Natural Earth water",
            "source_registration": "ordinary matching chip XML and product VH SAFE annotation",
            "support": "native same-chip complete rectangle, every sample finite, both target halves and the guards nonzero",
            "selection": "unchanged maximum valid margin with original lexical chip order",
        },
        "excluded_same_acquisition_training_and_calibration": ["20200719"],
        "target_domain_or_formal_confirmation_scored": False,
        "training_or_threshold_selection_performed": False,
    }
    return report, dict(days=days, calls=calls, labels=labels, features=features)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--temporary-npz", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    scratch = args.temporary_npz
    if scratch is not None:
        scratch = scratch.resolve()
        if scratch.suffix.lower() != ".npz" or scratch.is_relative_to(PUBLIC) or scratch.exists():
            parser.error("temporary NPZ must be a new .npz file outside the public staging directory")
    report, arrays = admit(args.project, args.data)
    if scratch is not None:
        with scratch.open("xb") as handle:
            np.savez_compressed(handle, **arrays)
    if args.report is not None:
        args.report.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    main()
