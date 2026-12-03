"""Check one externally dated point against the ordinary West development archive."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


PUBLIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PUBLIC / "west_dated_fixed_catalog"))
from catalog_audit import mask_query
from audit import ORIG_CUT, ordinary, origin, points, read, utm


DEVELOPMENT_DATES = ("20200824", "20200910")
RADII_METRES = (50, 120, 200)
CELL_METRES = 20


def per_date(data, day, projected):
    with np.load(ordinary(data / "paired_dense_teacher" / f"{day}_calls.npz"), allow_pickle=False) as file:
        candidates = file["ordinary"]
    with np.load(ordinary(data / "rd_local_scale_rank" / f"{day}_features.npz"), allow_pickle=False) as file:
        np.testing.assert_array_equal(file["full_calls"], candidates)
    reference = read(PUBLIC / "paired_dense_teacher" / f"scores_{day}.json")
    locked = reference["full_supported"]["models"]["ordinary"]["locked"]["cal_recall80"]
    alerts = candidates[:, 0] >= ORIG_CUT
    if int(alerts.sum()) != sum(locked["breakdown"].values()):
        raise ValueError("Original published operating point does not match this ordinary archive")

    grid = origin(data, day, candidates)
    xy = points(candidates, grid)
    position_distances = np.linalg.norm(xy - projected, axis=1)
    supported = mask_query(data, day, grid)
    point_supported = bool(supported(projected[None, :])[0])

    origin_cell = np.floor((projected - grid) / [CELL_METRES, -CELL_METRES]).astype(int)
    extent = int(np.ceil(max(RADII_METRES) / CELL_METRES)) + 1
    offsets = np.arange(-extent, extent + 1)
    col, row = np.meshgrid(origin_cell[0] + offsets, origin_cell[1] + offsets)
    centers = grid + CELL_METRES * np.column_stack((col.ravel() + .5, -row.ravel() - .5))
    measured = supported(centers)
    cell_distance2 = np.sum((centers - projected)**2, axis=1)

    result = {}
    for radius in RADII_METRES:
        keep = position_distances <= radius
        disk = cell_distance2 <= radius**2
        if not supported(xy[keep]).all():
            raise ValueError("An adjacent archived candidate is outside measured support")
        result[str(radius)] = {
            "eligible_20m_centres": int((disk & measured).sum()),
            "geometric_20m_centres": int(disk.sum()),
            "ordinary_original_candidates": int(keep.sum()),
            "prelocked_original_recall80_alarms": int((keep & alerts).sum()),
        }
    return {
        "site_inside_paired_full_mask": point_supported,
        "candidate_count_whole": len(candidates),
        "prelocked_alarm_count_whole": int(alerts.sum()),
        "within_radius_m": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Ordinary development-data root")
    parser.add_argument("--point-longitude", type=float, required=True)
    parser.add_argument("--point-latitude", type=float, required=True)
    args = parser.parse_args()
    projected = np.asarray(utm(args.point_longitude, args.point_latitude))
    result = {day: per_date(args.data.absolute(), day, projected) for day in DEVELOPMENT_DATES}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

