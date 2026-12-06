"""Bounded actual dual-clock replay at the fixed official July foundations."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
import time

import numpy as np
from scipy.signal import fftconvolve
from zstandard import ZstdDecompressor

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "baltic_5996_whole_water_steering"))
import measure as model
import sources as src

PRIMARY = runpy.run_path(str(BASE / "baltic_5996_dated_nongeneric_reference" / "probe.py"))
G = 31
DY, DX, WIDTH = 89, 2466, 19722
N = model.SLOW
OFFSETS = 500 * np.array(((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)))
NEIGHBOR = 16
TAPER = np.hanning(N)


def write(name, data):
    with (HERE / name).open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def plan(attrs, headers, sites):
    h, tag, address, _ = headers
    shapes, _ = attrs["catalog"]
    foot, physical = shapes[G]
    orbit, times, quat, carrier, gain, ins, _, _ = attrs["production"]
    sea, map_to, _ = attrs["chart"]
    geoid, _ = attrs["geoid"]
    orientation, _ = attrs["eop"]
    assert abs(tag[0] - physical["sensing"]) < 2e-5
    assert len(sites) == 10 and all(foot.covers(p) for p in sites)
    xy = np.array([src.GEO.equal_area(p.x, p.y) for p in sites])
    mapped = np.floor(xy / src.SCALE).astype(int)
    control_xy = xy[:, None] + OFFSETS[None, :]
    control_lon, control_lat = src.GEO.inverse(control_xy[..., 0], control_xy[..., 1])
    control_cells = np.floor(control_xy.reshape(-1, 2) / src.SCALE).astype(int)
    selected = set(map(tuple, control_cells))
    regular_grid = src.GEO.grid

    def restrict(*args):
        grid = regular_grid(*args)
        return np.array([q for q in grid if tuple(q) in selected], dtype=grid.dtype).reshape(-1, 2)

    src.GEO.grid = restrict
    try:
        coverage, supports = model.calculate(
            G, h, tag, address, shapes[G], (orbit, times, quat, carrier), orientation,
            (sea, map_to), geoid, ins["iw3_azimuth_steering_rate_deg_per_second"], 0., gain, 17218)
    finally:
        src.GEO.grid = regular_grid
    assert all(tuple(x) in supports["code_6_shared"] for x in mapped)
    known = [tuple(x) in set(map(tuple, mapped)) for x in control_cells]
    site_flags = np.tile([True, False, False, False, False], len(sites))
    matched = {key: [sum(tuple(x) in support and bool(is_site) for x, is_site in zip(control_cells, site_flags)),
                     sum(tuple(x) in support and not bool(is_site) for x, is_site in zip(control_cells, site_flags))]
               for key, support in supports.items() if key in {"range_phase", "code_6_shared", "focused_6_shared"}}
    cell_xy = np.repeat(mapped[:, None, :] * src.SCALE, 4, axis=1)
    corner = cell_xy + 500 * np.array(((0, 0), (0, 1), (1, 0), (1, 1)))
    lon, lat = src.GEO.inverse(corner[..., 0], corner[..., 1])
    height = model.altitude(geoid, lon, lat)
    centres = src.GEO.xyz(lon.mean(1), lat.mean(1), height.mean(1))
    control_height = model.altitude(geoid, control_lon, control_lat)
    xyz = src.GEO.xyz(control_lon, control_lat, control_height)
    assert xyz.shape == (10, 5, 3)
    axes, _ = model.OLD["frames"](orbit, tag[src.TARGET_ROWS], (times, quat), orientation)
    primary = tag - h["rank"] * h["pri"]
    pointing, *_ = model.OLD["bracketed_axes"](axes, primary)
    commands = (address - model.ADDR_ZERO) * model.ANGLE_PER_ADDR
    starts, _ = model.geometrical_starts(orbit, centres, primary, pointing, commands)
    n_chirp = round(model.FS * h["tx_pulse_length"])
    assert n_chirp == WIDTH - 17218 + 1
    sample_m = src.C / (2 * model.FS)
    origin = src.C / 2 * (h["rank"] * h["pri"] + h["swst"])
    selections = []
    chosen = set()
    migration = []
    retimed_lag_delta = []
    projected_range_valid = []
    for row, points in zip(starts, xyz, strict=True):
        tx = primary[row:row + N][None, :] - np.array([0., h["swst"]])[:, None]
        vector = points[:, None, None, :]
        send = np.linalg.norm(vector - orbit(tx), axis=-1)
        arrive = tx + 2 * send / src.C
        for _ in range(4):
            ranges = (send + np.linalg.norm(vector - orbit(arrive), axis=-1)) / 2
            next_arrive = tx + 2 * ranges / src.C
            residual = np.max(abs(next_arrive - arrive))
            arrive = next_arrive
        assert residual < 2e-13
        lags = np.rint((ranges - origin) / sample_m).astype(int)
        low = int(lags.min()) - NEIGHBOR
        high = int(lags.max()) + NEIGHBOR + n_chirp - 1
        assert low >= 0 and high < WIDTH
        ys = tuple(range(int(row) // DY, int(row + N - 1) // DY + 1))
        xs = tuple(range(low // DX, high // DX + 1))
        chosen.update((i, j) for i in ys for j in xs)
        migration.extend(np.ptp(lags[0], axis=-1).tolist())
        retimed_lag_delta.extend(np.max(abs(lags[:, 0, :] - lags[:, 1, :]), axis=-1).tolist())
        range_low, range_high = coverage["guard_range_limits_m"]
        projected_range_valid.extend(np.all((ranges > range_low) & (ranges < range_high), axis=(1, 2)))
        cycles = 4 * np.pi * carrier / src.C * (ranges - ranges.mean(axis=-1, keepdims=True))
        selections.append((int(row), ys, xs, lags, cycles))
    assert 0 < len(chosen) <= 40
    assert all(projected_range_valid)
    ticks = np.arange(n_chirp) / model.FS
    ref = np.exp(2j * np.pi * (h["tx_pulse_start_freq"] * ticks + .5 * h["tx_ramp_rate"] * ticks**2)) / np.sqrt(n_chirp)
    relevant = [HERE / "PROTOCOL.md", HERE / "measure_fixed.py", BASE / "baltic_5996_whole_water_steering" / "audit.json",
                BASE / "baltic_5996_dated_nongeneric_reference" / "cells.json"]
    commitment = {p.name: sha256(p.read_bytes()).hexdigest() for p in relevant}
    return selections, chosen, ref, {"source_commitments_sha256": commitment, "scope_sites": len(sites),
             "scope_controls": len(known) - len(sites), "control_cell_contains_any_legal_position":int(np.count_nonzero(np.array(known) & ~site_flags)),
             "site_control_support_counts": matched, "matched_apertures_by_unique_start":len(set(starts)),
             "actual_planned_tile_count": len(chosen), "read_bound_science_bytes": 430000 * len(chosen),
             "planned_tiles_sha256":sha256(json.dumps(sorted(chosen)).encode()).hexdigest(),
             "retimed_lag_delta_samples_min_max":[min(retimed_lag_delta),max(retimed_lag_delta)],
             "exact_site_range_migration_samples_min_max":[min(migration),max(migration)],
             "witness_start_match_count":int(np.count_nonzero(starts == src.TARGET_ROWS.start)),
             "precise_orbit":src.ORBIT,"burst_concept":physical["concept"]}


def fetch(chunk):
    y, x = chunk
    u = src.ROOT + f"burst_{G}/echo/c/{y}/{x}"
    for attempt in range(3):
        try:
            b, receipt = src.SOURCE.read(u, 430000, class_="echo")
            z = ZstdDecompressor().decompress(b, max_output_size=8 * DY * DX)
            wave = np.frombuffer(z, dtype="<c8").reshape(DY, -1)[:, :min(DX, WIDTH - x * DX)]
            assert len(z) in (8 * DY * DX, 8 * DY * min(DX, WIDTH - x * DX))
            assert np.isfinite(wave).all() and np.any(wave)
            return chunk, wave, {k: v for k, v in receipt.items() if k not in {"url", "query"}}
        except Exception:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def readout(tiles, selections, ref):
    resp = []
    checks = []
    for start, ys, xs, lags, cycles in selections:
        slab = np.vstack([np.hstack([tiles[y, x] for x in xs]) for y in ys])
        first = start - ys[0] * DY
        iq = slab[first:first + N].astype(np.complex128)
        rc = fftconvolve(iq, ref[::-1].conj()[None, :], mode="valid", axes=1)
        rel = lags - xs[0] * DX
        offsets = rel[..., None] + np.arange(-NEIGHBOR, NEIGHBOR + 1)
        assert offsets.min() >= 0 and offsets.max() < rc.shape[1]
        for pulse in (0, N // 2, N - 1):
            i = rel[0, 0, pulse]
            expected = np.vdot(ref, iq[pulse, i:i+len(ref)])
            checks.append(abs(rc[pulse, i] - expected) / np.max(abs(rc[pulse])))
        sample = rc[np.arange(N)[None,None,:,None], offsets]
        compensation = TAPER * np.exp(1j * cycles)
        coherent = abs(np.einsum("ptnk,ptn->ptk", sample, compensation))**2
        exact = sample[..., NEIGHBOR]
        reversed_sign = abs(np.einsum("ptn,ptn->pt", exact, compensation.conj()))**2
        no_phase = abs(exact @ TAPER)**2
        resp.append(np.stack([coherent[..., NEIGHBOR], coherent.max(axis=-1), reversed_sign, no_phase]))
    assert max(checks) < 1e-12
    response = np.array(resp)
    assert np.isfinite(response).all() and np.all(response > 0.)
    out = {}
    for metric, a in zip(("exact", "range_peak"), response.transpose(1,0,2,3)[:2], strict=True):
        target = a[:, 0]
        controls = a[:, 1:]
        power = 10 * np.log10(target / np.median(controls, axis=1))
        winners = np.all(target[:, None] > controls, axis=1)
        out[metric] = {"per_clock_target_vs_offset_median_db":np.median(power, axis=0).tolist(),
                       "per_clock_target_vs_offset_range_db":[power.min(0).tolist(),power.max(0).tolist()],
                       "per_clock_beats_offset_median":np.sum(power > 0, axis=0).tolist(),
                       "per_clock_beats_all_four":winners.sum(0).tolist(),
                       "beats_all_four_in_both_clocks":int(winners.all(1).sum())}
    a, b, c = response[:, (0, 2, 3), 0, :].transpose(1,0,2)
    out["phase_checks"] = {"per_clock_nominal_beats_reversed":np.sum(a > b, axis=0).tolist(),
                            "per_clock_nominal_beats_uncompensated":np.sum(a > c, axis=0).tolist(),
                            "per_clock_nominal_over_reversed_median_db":np.median(10 * np.log10(a/b), axis=0).tolist(),
                            "per_clock_nominal_over_uncompensated_median_db":np.median(10 * np.log10(a/c), axis=0).tolist()}
    out["direct_chirp_numeric_check"] = {"witness_count":len(checks),"max_relative_error":float(max(checks))}
    return out


def main():
    with ThreadPoolExecutor(max_workers=7) as pool:
        fns = {"production":src.production,"catalog":src.catalog,"chart":src.chart,"geoid":src.geoid,"eop":src.earth_orientation}
        metadata = {k: pool.submit(f) for k,f in fns.items()}
        packets = pool.submit(src.packets, G)
        notice = pool.submit(PRIMARY["notice"], ("in_force_2025_07_24",PRIMARY["NOTICES"]["in_force_2025_07_24"]))
        attrs = {k: f.result() for k,f in metadata.items()}
        headers = packets.result()
        _, sites, legal = notice.result()
    print("Public source metadata verified", flush=True)
    picks, chunks, ref, lock = plan(attrs, headers, sites)
    lock["legal_source"] = legal
    write("prelock.json", lock)
    print("Prelocked", len(picks), "sites and", len(chunks), "actual wave chunks", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(fetch, sorted(chunks)))
    tiles = {k:a for k,a,_ in rows}
    print("Actual echo chunks verified", len(tiles), flush=True)
    stats = readout(tiles, picks, ref)
    data = {"clock_order":["packet_minus_rank_pri", "packet_minus_rank_pri_minus_swst"],"plan":lock,
            "readout":stats,"source_wave_aggregated_receipt":[r for _,_,r in rows],
            "actual_wave_bytes":sum(r["bytes"] for _,_,r in rows),"source_metadata_receipts":attrs["production"][-1]+attrs["catalog"][-1]+attrs["geoid"][-1]+[attrs["chart"][-1],attrs["eop"][-1]]+headers[-1],
            "positions_retained":0,"entries_attribution_certain":0,"formal_detection_metrics":None}
    write("receipt.json", data)
    print(json.dumps(stats,sort_keys=True),flush=True)


if __name__ == "__main__":
    main()
