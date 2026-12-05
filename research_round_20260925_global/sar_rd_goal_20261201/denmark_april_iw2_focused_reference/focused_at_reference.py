"""Fixed focused-image check near one reviewed AIS point. No point output."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from compare import UTM_EPSG, catalog_validation, sample_pol
from compact_grd import compact_reader
from rd_visibility import admitted_position


def peaks(values, radius, offsets):
    search = radius <= 200
    guard = (radius >= 220) & (radius <= 320)
    coverage = {"search_points": int(search.sum()), "guard_points": int(guard.sum()),
                "valid_search_points": int(np.isfinite(values[search]).sum()),
                "valid_guard_points": int(np.isfinite(values[guard]).sum())}
    if not np.isfinite(values[search | guard]).all():
        return None, None, coverage
    anchor = float(np.median(values[guard]))
    mask = (values == maximum_filter(values, 3)) & search & (values >= anchor + 8)
    return offsets[mask], float(np.max(values[search]) - anchor), coverage


def run(project, grid, ais, output, compact=False):
    sys.path.insert(0, str(project / "west_grd_polar_contrast"))
    from polar_reader import PolarGRD

    reader = compact_reader(PolarGRD) if compact else PolarGRD

    position, _, _, _, receipt = admitted_position(project, grid, ais)
    catalog_validation()
    transform = Transformer.from_crs(4326, UTM_EPSG, always_xy=True)
    offsets = np.stack(np.meshgrid(np.arange(-330, 331, 10), np.arange(-330, 331, 10)), -1)
    radius = np.linalg.norm(offsets, axis=-1)
    positions = offsets[None, ...] + transform.transform(*position)
    no_cache = output.parent / "no_reference_focused_cache"
    if no_cache.exists() or no_cache.is_symlink():
        raise ValueError("This COG comparison has no local image cache")
    with ThreadPoolExecutor(max_workers=2) as pool:
        arms = list(pool.map(lambda p: sample_pol(reader, p, positions, no_cache), ("VV", "VH")))
    (a, ma, av), (b, mb, bv) = [peaks(x[0], radius, offsets) for x, _ in arms]
    near = match_count = None
    if a is not None and b is not None:
        edges = cdist(a, b)
        penalty = (min(len(a), len(b)) + 1) * 31
        left, right = linear_sum_assignment(np.where(edges <= 30, edges, penalty))
        matches = [(i, j) for i, j in zip(left, right) if edges[i, j] <= 30]
        match_count = len(matches)
        near = min((np.linalg.norm((a[i] + b[j]) / 2) for i, j in matches), default=None)
    summary = dict(ais_references=1, archive_crc32=receipt["crc32_of_public_csv"],
                   search_radius_m=200, guard_radius_m=[220, 320], focus_peak_threshold_db=8,
                   vv_peaks=None if a is None else len(a), vh_peaks=None if b is None else len(b),
                   vv_max_above_guard_db=ma, vh_max_above_guard_db=mb,
                   coverage={"VV": av, "VH": bv}, paired_peaks_at_30m=match_count,
                   nearest_paired_peak_m=None if near is None else float(near),
                   measurement_receipts={pol: item for pol, (_, item) in zip(("VV", "VH"), arms)},
                   formal_rd_detection_scored=False, coordinates_and_pixels_saved=False)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("grid", type=Path)
    parser.add_argument("official_cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compact", action="store_true", help="Use bounded annotation ranges validated against TIFF tiepoints")
    args = parser.parse_args()
    run(args.project, args.grid, args.official_cache, args.output, args.compact)
