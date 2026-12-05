"""Transfer fixed Norway native RD background gates to bounded Danish IW2 water."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
from scipy.signal import fftconvolve
from shapely.geometry import Point, box
from shapely.ops import transform, unary_union

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
MEASURE = BASE / "denmark_april_iw2_geometry"
REF = BASE / "denmark_april_iw2_focused_reference"
GRID = {
    30: (BASE / "denmark_other_iw2_admission" / "grid30_500_common_minus6.json", 24),
    33: (REF / "grid500_common_minus6.json", 18),
}
BASIS = ("original", "range_os_at_same_doppler", "range_os_offset_doppler_sham")
TO_WGS = Transformer.from_crs(6933, 4326, always_xy=True)
TO_LOCAL = Transformer.from_crs(6933, 32633, always_xy=True)
WGS_GRID = Transformer.from_crs(4326, 6933, always_xy=True)
WGS_LOCAL = Transformer.from_crs(4326, 32633, always_xy=True)
AREA = .0625
ARCHIVE = "https://s3.eu-central-1.amazonaws.com/aisdata.ais.dk/2024/aisdk-2024-04-03.zip"


def digest(x):
    return sha256(x).hexdigest()


def array_digest(rows):
    return digest(np.asarray(rows, dtype="<f8").tobytes())


def write(name, data):
    path = HERE / name
    body = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != body:
            raise ValueError(f"Use a separate run for changed {name}")
    else:
        path.write_bytes(body)
    return digest(body)


def lock_grid():
    all_cells = {}
    receipts = {}
    for g, (path, expected) in GRID.items():
        body = path.read_bytes()
        item = json.loads(body)
        parent = np.asarray(item["centers_6933"], dtype=int)
        if parent.shape != (expected, 2) or item["epsg"] != 6933 or item["cell_size_m"] != 500:
            raise ValueError("Wrong geometry-only published water grid")
        children = parent[:, None, :] + np.array([[-125, -125], [-125, 125], [125, -125], [125, 125]])
        child_cells = sorted({tuple(int(y) for y in x) for x in children.reshape(-1, 2)})
        if len(child_cells) != expected * 4:
            raise ValueError("Existing water parent cells overlap within a burst")
        all_cells[g] = np.array(child_cells)
        receipts[g] = dict(parent_grid_sha256=digest(body), nominal_children=len(child_cells))
    count = len({tuple(x) for p in all_cells.values() for x in p})
    held = write("prelock.json", dict(preregistered_protocol_sha256=digest((HERE / "PROTOCOL.md").read_bytes()),
        burst_grids=receipts, nominal_unique_water_cells=count, nominal_exposure_km2=count * AREA,
        first_pulse_index_inclusive=695, last_pulse_index_inclusive=758, label_positions_opened=False,
        nominal_geo_pfa=1e-4, los_speed_m_s=6., subgrid_epsg=6933, spatial_dedup_epsg=32633))
    return all_cells, held


def verified_sources(danish, nor):
    src = danish["src"]
    geometry = json.loads((MEASURE / "geometry.json").read_bytes())
    previous_30 = json.loads((BASE / "denmark_iw2_group30_blind" / "results_lock.json").read_bytes())
    g33_meta = tuple(i["sha256"] for i in geometry["receipts"][:2])
    g33_echo = [i["sha256"] for i in geometry["receipts"] if i.get("data_class") == "echo"]
    readers = {30: (tuple(previous_30["metadata_sha256"]), previous_30["echo_object_sha256"]), 33: (g33_meta, g33_echo)}
    previous_transport = {(i["url"], i["bytes"]): i["sha256"] for i in geometry["receipts"]}
    read = src.read

    def with_retry(*a, **k):
        return nor["retry"](read, *a, **k)

    windows = {}
    echo = {}
    with patch.object(src, "read", with_retry):
        with ThreadPoolExecutor(max_workers=3) as pool:
            production_future = pool.submit(danish["production"])
            tasks = {g: pool.submit(danish["group"], g, info[0]) for g, info in readers.items()}
            production = production_future.result()
            for g, reply in tasks.items():
                w, _, receipts = reply.result()
                fresh_echo = [i for i in receipts if i.get("data_class") == "echo"]
                if [i["sha256"] for i in fresh_echo] != readers[g][1] or len(fresh_echo) != 16:
                    raise ValueError("Ordinary publicly measured burst waveform digest changed")
                if w["row_range"] != (695, 759) or w["header"]["rank"] != production["rank"] or abs(w["header"]["pri"] - production["pri"]) > 1e-12:
                    raise ValueError("Physically verified window and range timing changed")
                windows[g], echo[g] = w, receipts
    if any(previous_transport.get((i["url"], i["bytes"])) != i["sha256"] for i in production["receipts"]):
        raise ValueError("The previously measured Danish production calibration changed")
    return production, windows, echo


def normalized_range(geo, production, w):
    proof = geo.prepare(w, production)
    h = w["header"]
    n = proof["processing"]["reference_chirp_samples"]
    t = np.arange(n) / geo.FS
    chirp = np.exp(2j * np.pi * (h["tx_pulse_start_freq"] * t + .5 * h["tx_ramp_rate"] * t * t)) / np.sqrt(n)
    rc = fftconvolve(w["iq"].astype(np.complex128), chirp[None, ::-1].conj(), axes=1, mode="valid")
    return proof, rc.astype(np.complex64)


def scan(g, cells, geo, production, window, rc, nor):
    xy = cells[:, None, :] + np.array([[-125, -125], [-125, 125], [125, -125], [125, 125]])
    targets = geo.xyz(*TO_WGS.transform(xy[:, :, 0], xy[:, :, 1]))
    t = window["tx_time"]
    dt = t - t.mean()
    path, _ = geo.two_way(production["orbit"], targets, t)
    vel_scale = 2 * production["carrier"] / geo.C
    pred = -vel_scale * (path @ dt) / (dt @ dt)
    index = (path - window["nominal_r0"]) * (2 * geo.FS / geo.C)
    lower = np.floor(index.min(axis=(1, 2))).astype(int) - 1
    upper = np.ceil(index.max(axis=(1, 2))).astype(int) + 1
    f_low = np.floor(((pred.min(axis=1) - vel_scale * nor["LOS_SPEED"]) / window["prf"] + .5) * 64).astype(int) - 1
    f_high = np.ceil(((pred.max(axis=1) + vel_scale * nor["LOS_SPEED"]) / window["prf"] + .5) * 64).astype(int) + 1
    physical = (lower >= 48) & (upper + 48 < rc.shape[1]) & (f_high - f_low + 1 < 64)
    bounds = np.column_stack((lower, upper, f_low, f_high))[physical]
    rx = rc * np.hanning(64).astype(np.float32)[:, None]
    p = abs(np.fft.fftshift(np.fft.fft(rx, axis=0, norm="ortho"), axes=0)) ** 2
    ratios, peaks, opportunities = nor["search_frame"](p, bounds)
    found = []
    tested = 0
    xy_utm = np.stack(TO_LOCAL.transform(*cells[physical].T), axis=1)
    for (l, r, f, z), (x, y) in zip(bounds, xy_utm, strict=True):
        freqs = np.arange(f, z + 1) % 64
        section = ratios[np.ix_(freqs, np.arange(l, r + 1))]
        tested += int(section.size)
        ki, ri = np.unravel_index(np.argmax(section), section.shape)
        score = float(section[ki, ri] / nor["multiplier"](int(section.size)))
        if score > 1.:
            found.append((score, g, 0, int(freqs[ki]), int(l + ri), float(x), float(y)))
    return found, {tuple(int(x) for x in row) for row in cells[physical]}, dict(
        number_full_native_range_cells=int(physical.sum()), finite_RD_shape=list(p.shape),
        pre_dedup_candidates=len(found), total_grid_native_locations_with_repeats=tested,
        unique_native_test_locations=opportunities, measured_local_peaks=peaks,
        prior_distance_check=window["processing"]["max_direct_range_error"],
        prior_fft_energy_check=window["processing"]["parseval_error"])


def after_commit(ordinary_archive, gates, tested, utc, locked):
    reader = runpy.run_path(str(BASE / "west_independent_reference_followup" / "probe.py"))["ArchiveBytes"]
    try:
        archive = reader(ARCHIVE, 64 << 10)
        with ZipFile(archive) as file:
            member, = [m for m in file.infolist() if m.filename.lower().endswith(".csv")]
        ref = dict(url=ARCHIVE, public_archive_bytes=archive.length, official_directory_read_bytes=archive.received,
                   official_CSV_CRC32=f"{member.CRC:08x}", official_directory_verified=True)
        if archive.length != 549963316 or member.CRC != 0x2f8e59cc:
            raise ValueError("The publisher's April reference archive is not the prior official object")
    except Exception as e:
        ref = dict(url=ARCHIVE, official_directory_verified=False, transport_issue=type(e).__name__)
        if ordinary_archive:
            raise
    if ordinary_archive is None:
        return dict(blind_sha256=locked, source=ref, original_reference_positions_read=False,
                    newly_matched_known_references=None, whole_population_ship_truth=None,
                    missing_source="Standalone verified public aisdk-2024-04-03.zip")
    with patch.object(sys, "path", sys.path.copy()):
        optional = runpy.run_path(str(REF / "official_reference.py"))
    refs = {}
    source_rows = {}
    for g, cells in tested.items():
        support = unary_union([box(x-125, y-125, x+125, y+125) for x, y in cells])
        tracks, meta, interpolate = optional["read_tracks"](
            BASE, transform(TO_WGS.transform, support), None, ordinary_archive, burst=g, center=utc[g])
        source_rows[g] = meta
        for key, samples in tracks.items():
            p, _ = interpolate(samples, utc[g], 30)
            if p is not None and support.covers(Point(WGS_GRID.transform(*p))):
                refs.setdefault(key, {})[g] = WGS_LOCAL.transform(*p)
    outcomes = {}
    for label, rows in gates.items():
        matrix = np.full((len(rows), len(refs)), np.inf)
        for i, (_, g, _, _, _, x, y) in enumerate(rows):
            for j, d in enumerate(refs.values()):
                if g in d:
                    u, v = d[g]
                    matrix[i, j] = np.hypot(x-u, y-v)
        outcomes[label] = {}
        for radius in (120, 200, 240):
            found = matrix <= radius
            i, j = linear_sum_assignment(np.where(found, matrix, 1e6))
            outcomes[label][radius] = int(np.count_nonzero(found[i, j]))
    return dict(blind_sha256=locked, source=ref, original_reference_positions_read=True,
                newly_matched_known_references=len(refs), cohort_comparisons=outcomes,
                public_query_receipts_by_group=source_rows, whole_population_ship_truth=None)


def main(ordinary_archive):
    cells, locked = lock_grid()
    # These source modules define readers. No position source is called at this stage.
    signal = runpy.run_path(str(BASE / "norway_06685c_blind_signal_controls" / "replay_signal.py"))
    nor = runpy.run_path(str(BASE / "norway_06685c_blind_OS_CFAR" / "detect.py"))
    danish = runpy.run_path(str(MEASURE / "measure_iw2.py"))
    geo = danish["geo"]
    print("Danish geometry and thresholds committed. Opening two public 64-pulse groups.", flush=True)
    production, windows, source = verified_sources(danish, nor)
    measured = {}
    candidate = []
    tested = {}
    checked = {}
    utc = {}
    for g, w in windows.items():
        info, rc = normalized_range(geo, production, w)
        utc[g] = float(danish["src"].EPOCH.timestamp() + np.mean(w["time"][[0,-1]]))
        observed, tested[g], checked[g] = scan(g, cells[g], geo, production, info, rc, nor)
        candidate.extend(observed)
        for r in observed:
            key = r[1:5]
            if key not in measured:
                out, _, _ = signal["measure_one"](rc, *key[1:], nor["RSH"].tolist(), nor["DSH"].tolist())
                measured[key] = out
    original, dedup = nor["dedup"](candidate)
    gates = {k: [] for k in BASIS}
    gates["original"] = original
    missing = 0
    for r in original:
        stats = measured[r[1:5]]
        if stats is None:
            missing += 1
            continue
        for name, ratio in stats.items():
            if r[0] * ratio > 1.:
                gates[name].append(r)
    exposure = len(set.union(*tested.values())) * AREA
    if not exposure:
        raise ValueError("No actual full calibrated underwater search rectangle")
    results = {k: dict(alerts=len(rows), by_burst={g:sum(r[1]==g for r in rows) for g in tested},
                       alerts_per_km2=len(rows)/exposure, anonymous_candidate_array_sha256=array_digest(rows))
               for k, rows in gates.items()}
    echoes = sum(i["bytes"] for rr in source.values() for i in rr if i.get("data_class") == "echo")
    blind = write("blind_transfer.json", dict(prelock_sha256=locked, physical_area_km2=exposure,
        measured_cells=len(set.union(*tested.values())), unique_acquisitions=1, independent_of_Norway_acquisition=True,
        gates=results, by_burst=checked, original_dedup=dedup, range_control_missing_data=missing,
        original_reference_positions_read=False, waveform_bytes=echoes,
        source_total_bytes=sum(i["bytes"] for rr in source.values() for i in rr)+sum(i["bytes"] for i in production["receipts"]),
        reader_by_group=source, calibration=production["receipts"]))
    print("Danish blind transfer committed. Only bounded reference checks follow.", flush=True)
    write("reference_status.json", after_commit(ordinary_archive, gates, tested, utc, blind))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ordinary-official-archive", type=Path)
    args = p.parse_args()
    main(args.ordinary_official_archive)
