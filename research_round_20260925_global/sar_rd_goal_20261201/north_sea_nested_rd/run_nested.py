"""Freeze three nested real aperture rankings before reading the same civil reference."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_erosion
import shapely
from shapely.geometry import box, shape
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "north_sea_anchored_case"))
from blind import CAT, CONTROL_BINS, KEY, PHASE

PULSES = (64, 128, 256)
LIMIT = 14 << 20
QUERIES = ("true", "opposite", "shift16")
ARMS = tuple(f"n{n}_{query}" for n in PULSES for query in QUERIES)
PROTOCOL = HERE / "PROTOCOL_ZH.md"
RANGE_METRES = (50, 120, 200)


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, record):
    with path.open("xb") as file:
        file.write((json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf8"))


def middle_window(count, parent_count):
    lead = (parent_count - count) // 2
    return slice(lead, lead + count)


def interpolation_settings(doppler_hz, carrier_hz, window_time):
    centered = window_time - window_time.mean()
    slope = centered / np.dot(centered, centered)
    step = float(np.diff(doppler_hz).mean())
    np.testing.assert_allclose(np.diff(doppler_hz), step, atol=1.e-9, rtol=0.)
    return slope, step, carrier_hz


def sample(points, pvp, transforms, sign, c, interpolate):
    """Reuse the real 256-pulse geometry for all lengths, keeping own-grid readouts."""
    tx, rx, srp = (pvp[name] for name in ("TxPos", "RcvPos", "SRPPos"))
    reference = np.linalg.norm(tx - srp, axis=1) + np.linalg.norm(rx - srp, axis=1)
    setup = {}
    output = np.empty((len(ARMS), len(points)), dtype=np.float32)
    for n, transform in transforms.items():
        window = middle_window(n, len(tx))
        hz = transform["doppler_hz"]
        slope, step, fc = interpolation_settings(hz, transform["centered_carrier_hz"], pvp["TxTime"][window])
        delays = 2 * transform["relative_range_m"] / c
        setup[n] = (window, hz, slope, step, fc, delays, transform["power"],
                    np.roll(transform["power"], -CONTROL_BINS, axis=0))
    for first in range(0, len(points), 512):
        index = slice(first, first + 512)
        p = points[index, None, :]
        tau = (np.linalg.norm(tx - p, axis=2) + np.linalg.norm(rx - p, axis=2) - reference) / c
        for k, n in enumerate(PULSES):
            window, hz, slope, _, fc, delays, power, shifted = setup[n]
            local = tau[:, window]
            frequency = (sign * fc) * (local @ slope)
            d = local.mean(axis=1)
            output[3*k, index] = interpolate(power, frequency, d, hz, delays)
            output[3*k+1, index] = interpolate(power, -frequency, d, hz, delays)
            output[3*k+2, index] = interpolate(shifted, frequency, d, hz, delays)
    return output


def prepare_imports(research):
    sys.path[:0] = [str(research / "tools_local"), str(research / "denmark_rd_blind_search"),
                    str(PUBLIC / "public_motion_rd_transfer")]


def lock_search(research, scratch, ocean_path):
    prepare_imports(research)
    from pyproj import Transformer
    from measure import MemoryPhaseFile, alerts, companion_footprint, geometry, spectrum_at, view_readout
    from sample import C, calculate, metadata, pvp_array, read_window
    from search import ring_sum, score_grid

    scratch.mkdir(exist_ok=False)
    if (HERE / "lock.json").exists():
        raise FileExistsError("Use a distinct output for independent replay")
    protocol_hash = hash_file(PROTOCOL)
    catalogue = CAT + KEY + "/" + KEY + ".json"
    focused = KEY.replace("_CPHD_", "_GEO_")
    focused_catalogue = CAT + focused + "/" + focused + ".json"
    footprint = companion_footprint({"catalogue_item": catalogue, "gec_catalogue_item": focused_catalogue})
    boundary = box(*footprint.bounds)
    ocean = json.loads(ocean_path.read_bytes())["features"]
    sea = unary_union([shapely.make_valid(f).intersection(boundary) for r in ocean
                       if (f := shape(r["geometry"])).intersects(boundary)])
    water = footprint.intersection(sea)
    assert water.is_valid and not water.is_empty

    class BoundedPhase(MemoryPhaseFile):
        def part(self, start, amount):
            if self.total_read + amount > LIMIT:
                raise ValueError("The complete CPHD read exceeds 14 MiB")
            return super().part(start, amount)

    legacy = json.loads((PUBLIC / "north_sea_anchored_case" / "blind.json").read_bytes())
    payload = BoundedPhase(PHASE)
    try:
        info = metadata(payload)
        _, xml, _, sign, signal = info
        assert signal == "CI4"
        chan, first_pvp = pvp_array(payload, info, 0, 1)
        n_vectors = int(chan.findtext("NumVectors"))
        _, last_pvp = pvp_array(payload, info, n_vectors - 1, 1)
        raw, pvp, first = read_window(payload, info, rank_fraction=.5, pulse_count=max(PULSES))
        assert payload.etag == legacy["source_etag"] and n_vectors == legacy["full_vectors"]
        assert first + middle_window(64, len(raw)).start == legacy["first_central_vector"]
        spectra, details = {}, {}
        for n in PULSES:
            interval = middle_window(n, len(raw))
            p = {k: values[interval] for k, values in pvp.items()}
            spec = calculate(sign, raw[interval], p)
            spectra[n] = spec
            spacing = float(np.diff(spec["doppler_hz"]).mean())
            details[str(n)] = dict(
                first_vector=first+interval.start, vectors=n,
                endpoint_transmit_span_ms=float(np.ptp(p["TxTime"])*1e3),
                doppler_grid_step_hz=spacing, positive_control_shift_hz=spacing*CONTROL_BINS,
                transform=spec["aq"],
            )
            del spec["range_compressed"]
        del raw
        grid, _, plane = geometry(xml)
        wgs = Transformer.from_crs(4978, 4326, always_xy=True)
        meters = Transformer.from_crs(4978, 32631, always_xy=True)
        lon, lat, _ = wgs.transform(*np.moveaxis(grid, -1, 0))
        active = plane & shapely.intersects_xy(water, lon, lat)
        assert int(active.sum()) == legacy["nominal_grid_cells"]
        points = grid[active]
        del lon, lat, grid, plane
        print("nested CPHD measured", payload.total_read, "bytes", flush=True)
        values = sample(points, pvp, spectra, sign, C, spectrum_at)
        checks = np.linspace(0, len(points) - 1, 113, dtype=int)
        for i, n in enumerate(PULSES):
            interval = middle_window(n, len(pvp["TxTime"]))
            p = {k: v[interval] for k, v in pvp.items()}
            v = view_readout(points[checks], np.zeros((1, 3)), p["TxTime"].mean(), p, spectra[n], sign)[0]
            np.testing.assert_allclose(values[3*i, checks], v, equal_nan=True, atol=1.e-7, rtol=2.e-6)
        del spectra
        r, col = np.nonzero(active)
        r0, r1 = max(0, r.min() - 7), min(active.shape[0], r.max() + 8)
        c0, c1 = max(0, col.min() - 7), min(active.shape[1], col.max() + 8)
        target_rc = (r - r0, col - c0)
        size = (r1 - r0, c1 - c0)
        valid = np.zeros(size, dtype=bool)
        physical = np.isfinite(values) & (values > 0)
        valid[target_rc] = physical.all(axis=0)
        per_view = {str(n): int(physical[3*i:3*i+3].all(axis=0).sum()) for i, n in enumerate(PULSES)}
        count = ring_sum(valid.astype("i4"))
        interior = binary_erosion(valid) & (count >= 36)
        score_maps = []
        for arm in values:
            image = np.full(size, np.nan, dtype=np.float32)
            image[target_rc] = arm
            score_maps.append(score_grid(image, valid, interior, count))
        core = interior & np.logical_and.reduce([np.isfinite(a) for a in score_maps])
        xy = np.full((*size, 2), np.nan)
        x, y, _ = meters.transform(*points.T)
        xy[target_rc] = np.column_stack((x, y))
        ranked = {key: alerts(np.where(core, a, -np.inf), core, xy)
                  for key, a in zip(ARMS, score_maps, strict=True)}
        bank = scratch / "ordered_candidate_bank.npz"
        with bank.open("xb") as file:
            np.savez_compressed(file, joint_xy=xy[core], **ranked)
        assert protocol_hash == hash_file(PROTOCOL) and bank.stat().st_mtime_ns >= PROTOCOL.stat().st_mtime_ns
        lock = dict(
            source=PHASE, cphd_stac=catalogue, companion_focused_stac=focused_catalogue,
            cphd_bytes_read=payload.total_read, cphd_cap_bytes=LIMIT, etag=payload.etag,
            signal_format=signal, metadata_total_vectors=n_vectors,
            transmit_support_pvp_seconds=[float(first_pvp["TxTime"][0]), float(last_pvp["TxTime"][0])],
            spacing_m=24, nominal_common_footprint_cells=int(active.sum()),
            physically_valid_cells_by_pulse_length=per_view, physically_valid_nine_arms=int(valid.sum()),
            scoreable_common_cells=int(core.sum()), scoreable_common_area_km2=float(core.sum() * 24**2 / 1e6),
            spectrum_crosschecked_sample_count_per_native_length=len(checks),
            shortlisted_candidates={k: len(v) for k, v in ranked.items()},
            score_ge_four_all_footprint={k: int((v[:, 0] >= 4.).sum()) for k, v in ranked.items()},
            legacy_central64_start_reproduced=True, legacy_scoreable_cells=legacy["joint_scoring_cells"],
            pulse_windows=details, protocol_sha256=protocol_hash, source_code_sha256=hash_file(Path(__file__)),
            bank_sha256=hash_file(bank), exact_reference_read_during_search=False,
        )
        write(HERE / "lock.json", lock)
        print("Blind bank locked", int(core.sum()), "cells", flush=True)
    finally:
        payload.close()


def score_locked(research, scratch):
    prepare_imports(research)
    from pyproj import Transformer
    from score import NOTICE, notice

    lock = HERE / "lock.json"
    before = json.loads(lock.read_bytes())
    bank = scratch / "ordered_candidate_bank.npz"
    assert before["bank_sha256"] == hash_file(bank)
    assert before["protocol_sha256"] == hash_file(PROTOCOL) and before["source_code_sha256"] == hash_file(Path(__file__))
    assert lock.stat().st_mtime_ns >= bank.stat().st_mtime_ns >= PROTOCOL.stat().st_mtime_ns
    lon, lat, notice_sha = notice()
    projected = Transformer.from_crs(4326, 32631, always_xy=True)
    xy = np.array(projected.transform(lon, lat))
    results = {}
    with np.load(bank, allow_pickle=False) as data:
        grid_distance = float(np.linalg.norm(data["joint_xy"] - xy, axis=1).min())
        for name in ARMS:
            peaks = data[name]
            distance = np.linalg.norm(peaks[:, 1:] - xy, axis=1)
            by_radius = {}
            for radius in RANGE_METRES:
                found = np.flatnonzero(distance <= radius)
                by_radius[str(radius)] = dict(
                    highest_rank=int(found[0] + 1) if len(found) else None,
                    highest_score=float(peaks[found[0], 0]) if len(found) else None,
                    in_top_twenty=int((found < 20).sum()), score_at_least_four=int((peaks[found, 0] >= 4.).sum()),
                )
            results[name] = dict(closest_candidate_m=float(distance.min()), by_radius_m=by_radius,
                                 nearest_top_twenty_candidate_m=float(distance[:20].min()))
    write(HERE / "score.json", dict(
        reference_count=1, official_reference=NOTICE, official_reference_html_sha256=notice_sha,
        reference_accuracy_bound_not_reported=True, nearest_common_grid_cell_m=grid_distance,
        private_reference_material_opened=False, chronological_lock_sha256=hash_file(lock),
        by_arm=results,
    ))
    print("Scored one independent civil anchor; closest common grid distance", grid_distance, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("research", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--ocean", type=Path)
    args = parser.parse_args()
    if args.ocean:
        lock_search(args.research, args.scratch, args.ocean)
    else:
        score_locked(args.research, args.scratch)
