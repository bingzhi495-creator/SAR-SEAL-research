"""Audit complex VV/VH acquisition coordinates and sub-range sampling sensitivity."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_complete_rd_fallback"))
from extract_native import choose_native_crops, physical_locations, radar

DAYS = ("20200724", "20200824", "20200910")
WIDTH = 256
OFFSETS = np.array([(r, c) for r in range(-4, 5) for c in range(-4, 5)])
TRACK_TIME = np.arange(-WIDTH // 2, WIDTH // 2)
TAPER = np.hanning(WIDTH)


def quantiles(values):
    joint = np.concatenate(values) if values else np.empty(0)
    return dict(count=joint.size, median_p90_p99_max=np.percentile(
        joint, [50, 90, 99, 100]).tolist() if joint.size else [])


def track(parameters, lat, lon, raw_rows):
    geometry = parameters[0]
    row, col = radar.inverse_bilinear(geometry, lat, lon)
    in_map = (row >= 0) & (col >= 0) & (row <= 511) & (col <= 511)
    pulse = geometry.pulse(row)
    center = np.rint(pulse + .5).astype(int)
    measured, nominal = radar.window_support((parameters,), center, row, col, raw_rows)
    return row, col, pulse, center, measured[:, -1] & in_map, nominal[:, -1] & in_map


def complex_trace(raw, times, bins):
    left = np.floor(bins).astype(int)
    weight = bins - left
    side0, side1 = raw[times, left], raw[times, left + 1]
    return (1 - weight) * side0 + weight * side1


def coherent_shifts(raw, times, bins, rotation):
    power = []
    for off in (-.5, 0., .5):
        observed = complex_trace(raw, times, bins + off)
        power.append(np.abs(np.sum(observed * rotation, axis=1)) ** 2)
    return np.column_stack(power)


def audit_day(data, day, cutoff):
    with np.load(data / "paired_dense_teacher" / f"{day}_calls.npz", allow_pickle=False) as archive:
        ordinary = archive["ordinary"]
    positions = ordinary[ordinary[:, 0] >= cutoff, 1:].astype(int)
    inventory, _ = radar.raw_paths(day)
    selected, parameters = choose_native_crops(day, positions, inventory)
    group = defaultdict(list)
    for i, (name, _, width, _, _) in selected.items():
        group[name].append(i)
    count = Counter(ordinary_calls_at_fixed_cutoff=len(positions),
                    paired_center_64_or_256=len(selected),
                    paired_center_256=sum(bool(v[2] == WIDTH) for v in selected.values()),
                    unique_assigned_crops=len(group))
    shifts, differences = defaultdict(list), defaultdict(list)
    for name, candidates in group.items():
        geometry = parameters[name]
        _, row_count, vv, vh, _ = inventory[name]
        delta = [
            np.max(np.abs(np.asarray(x) - y))
            for x, y in zip(geometry[0][1:], geometry[1][1:], strict=True)
        ]
        for key, value in zip(("prf_hz", "slant_spacing_m", "wavelength_m",
                               "chirp_rate_hz_per_s", "start_seconds"), delta, strict=True):
            differences[key].append(np.atleast_1d(value))
        raw = [np.load(file, mmap_mode="r", allow_pickle=False) for file in (vv, vh)]
        points = (positions[candidates, None, :] + OFFSETS[None, :, :]).reshape(-1, 2)
        _, lon, lat, _ = physical_locations(day, points)
        tracks = [track(p, lat, lon, row_count) for p in geometry]
        row0, col0, pulse0, center0, valid0, nom0 = tracks[0]
        row1, col1, pulse1, center1, valid1, nom1 = tracks[1]
        both = valid0 & valid1
        count.update(dict(lattice_points=len(points), joint_points_256=int(both.sum()),
                          either_valid_only_points=int(np.sum(valid0 ^ valid1)),
                          either_nominal_only_points=int(np.sum(nom0 ^ nom1)),
                          joint_nominal_points=int(np.sum(nom0 & nom1)),
                          joint_complete_81=int(both.reshape(-1, 81).all(1).sum()),
                          joint_nominal_81=int((nom0 & nom1).reshape(-1, 81).all(1).sum()),
                          paired_center_pulse_mismatch=int(np.sum(both & (center0 != center1)))))
        for key, x, y in zip(("focused_row_px", "focused_col_px", "pulse_samples"),
                             tracks[0][:3], tracks[1][:3], strict=True):
            differences[key].append(np.abs(x[both] - y[both]))
        usable = np.flatnonzero(both & (center0 == center1))
        for start in range(0, len(usable), 128):
            ids = usable[start:start+128]
            center = center0[ids]
            times = center[:, None] + TRACK_TIME
            paths = []
            for p, row, col in zip(geometry, (row0, row1), (col0, col1), strict=True):
                bins, _, _ = radar.phase_coordinates(p, times, row[ids, None], col[ids, None])
                _, fd, rate = radar.phase_coordinates(p, center - .5, row[ids], col[ids])
                offset = TRACK_TIME + .5
                phase = fd[:, None] * offset + .5 * rate[:, None] * offset ** 2
                paths.append((bins, phase))
            count["compared_complex_samples_per_polarization"] += times.size
            differences["migrated_slant_bins"].append(
                np.max(np.abs(paths[0][0] - paths[1][0]), axis=1))
            differences["derotation_cycles"].append(
                np.max(np.abs(paths[0][1] - paths[1][1]), axis=1))
            traces = [complex_trace(r, times, bins) for r, (bins, _) in zip(raw, paths, strict=True)]
            finite = [np.isfinite(z) for z in traces]
            count["vv_nonfinite_complex_samples"] += int((~finite[0]).sum())
            count["vh_nonfinite_complex_samples"] += int((~finite[1]).sum())
            nonzero = [z != 0 for z in traces]
            for label, valid in zip(("vv", "vh"), nonzero, strict=True):
                count[label + "_exact_zero_complex_samples"] += int((~valid).sum())
            count["nonzero_sampling_mask_disagreements"] += int((nonzero[0] ^ nonzero[1]).sum())
            interior = np.logical_and.reduce([
                ((bins >= .5) & (bins < 510.5)).all(1) for bins, _ in paths])
            # A common conservative margin leaves the same sampled points for both shifted arms.
            if not interior.any():
                continue
            power = [coherent_shifts(r, times[interior], bins[interior],
                     np.exp(-2j * np.pi * phase[interior]) * TAPER)
                     for r, (bins, phase) in zip(raw, paths, strict=True)]
            eligible = np.logical_and.reduce([(np.isfinite(p) & (p > 0)).all(1) for p in power])
            effects = [10 * np.log10(p[eligible]) for p in power]
            effects = [p[:, (0, 2)] - p[:, 1:2] for p in effects]
            count["both_full_half_bin_shift_points"] += int(eligible.sum())
            for label, diff in zip(("vv", "vh", "vv_minus_vh"),
                                   (*effects, effects[0] - effects[1]), strict=True):
                shifts[label + "_absolute_db_change"].append(np.abs(diff).reshape(-1))
    return dict(counts=dict(count),
                absolute_model_differences={k: quantiles(v) for k, v in differences.items()},
                common_half_bin_shift={k: quantiles(v) for k, v in shifts.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    threshold = PUBLIC / "dense_polar_channels" / "thresholds.json"
    cutoff = radar.read(threshold)["locks"]["aligned"]["cal_recall80"]
    result = {}
    for day in DAYS:
        result[day] = audit_day(args.data, day, cutoff)
        print(day, result[day]["counts"], flush=True)
    args.output.write_text(json.dumps(dict(cutoff=cutoff, days=result),
                                          indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

