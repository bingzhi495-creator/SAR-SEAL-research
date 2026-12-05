"""Score all supported 50 m cells before joining the accepted public AIS reference."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.ndimage import maximum_filter1d

from rd_visibility import SHIFTS, admitted_position, read_qualified_aperture


def grids(path, parent_count=18):
    contents = path.read_bytes()
    fields = json.loads(contents)
    cells = np.asarray(fields["centers_6933"], dtype=float)
    if fields["epsg"] != 6933 or fields["cell_size_m"] != 500 or cells.shape != (parent_count, 2):
        raise ValueError("Expected the preregistered parent cells")
    d = np.arange(-225, 226, 50)
    points = (cells[:, None] + np.stack(np.meshgrid(d, d), -1).reshape(-1, 2)).reshape(-1, 2)
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError("The subgrid contains duplicate geometry")
    return points, sha256(contents).hexdigest()


def rd_peak_scores(power, freq, distance, pri, range0, spacing):
    prf = 1 / pri
    rows = np.rint((freq / prf + .5) * len(power)).astype(int) % len(power)
    cols = np.rint((distance - range0) / spacing).astype(int)
    valid = (cols + min(SHIFTS) - 18 >= 1) & (cols + max(SHIFTS) + 18 < power.shape[1] - 1)
    envelope = maximum_filter1d(maximum_filter1d(power, 5, axis=0, mode="wrap"), 37, axis=1)
    indices = np.flatnonzero(valid)
    dx = np.asarray(SHIFTS)
    core = envelope[rows[valid], cols[valid]]
    guard = envelope[rows[valid, None], cols[valid, None] + dx]
    scores = 10 * np.log10(core / np.median(guard, axis=1))
    selected = (scores >= 8) & (core > np.max(guard, axis=1))
    return indices[selected], scores[selected], int(valid.sum())


def suppress(points, ground, ids, scores):
    order = np.lexsort((points[ids, 0], points[ids, 1], -scores))
    chosen = []
    for i in order:
        actual = int(ids[i])
        if all(np.linalg.norm(ground[actual] - ground[prev]) >= 240 for prev in chosen):
            chosen.append(actual)
    return chosen


def save(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def run(project, grid, archive, output):
    points, geom_sha = grids(grid)
    geo, calibration, window, power, item_count, wave_bytes = read_qualified_aperture(project)
    ll = Transformer.from_crs(6933, 4326, always_xy=True).transform(*points.T)
    ground = np.stack(Transformer.from_crs(6933, 32633, always_xy=True).transform(*points.T), axis=-1)
    target = geo.xyz(*ll)
    transmit = window["tx_time"]
    centered = transmit - np.mean(transmit)
    path, _ = geo.two_way(calibration["orbit"], target, transmit)
    doppler_factor = -2 * calibration["carrier"] / geo.C
    frequency = doppler_factor * ((path @ centered) / np.dot(centered, centered))
    ids, scores, supported = rd_peak_scores(power, frequency, np.mean(path, axis=1), 1 / window["prf"],
                                            window["nominal_r0"], geo.C / (2 * geo.FS))
    chosen = suppress(points, ground, ids, scores)
    commitment = sha256(np.asarray(chosen, dtype="<i4").tobytes()
                        + ids.astype("<i4").tobytes() + scores.astype("<f8").tobytes()).hexdigest()
    lock = dict(physical_parent_area_km2=4.5, programmed_cells=len(points), grid_step_m=50,
                range_supported_cells=supported, range_score_grid_area_km2=supported * .0025,
                above_fixed_rule=len(ids), distinct_alarms_240m=len(chosen),
                qualification_sha256=geom_sha, score_commitment_sha256=commitment,
                rule=dict(difference_db=8, must_exceed_all_controls=True, exclusion_radius_m=240),
                original_byte_hashes_verified=item_count, waveform_bytes=wave_bytes,
                ais_loaded_for_proposals=False, coordinates_or_signal_saved=False)
    lock_path = output.with_name(output.stem + "_lock.json")
    save(lock_path, lock)

    position, _, _, _, receipt = admitted_position(project, grid, archive)
    match = np.asarray(Transformer.from_crs(4326, 32633, always_xy=True).transform(*position))
    nearest = min((np.linalg.norm(ground[i] - match) for i in chosen), default=None)
    result = dict(ais_reference_count=1, official_csv_crc32=receipt["crc32_of_public_csv"],
                  reports=len(chosen), nearest_report_m=None if nearest is None else float(nearest),
                  match_by_radius_m={r: int(nearest is not None and nearest <= r) for r in (120, 200, 240)},
                  blind_lock_sha256=sha256(lock_path.read_bytes()).hexdigest(),
                  primary_radius_m=200, complete_ship_truth=False, formal_engineering_scored=False)
    save(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("grid", type=Path)
    parser.add_argument("official_cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.project, args.grid, args.official_cache, args.output)
