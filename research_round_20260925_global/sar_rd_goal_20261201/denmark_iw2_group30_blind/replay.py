"""Replay the unchanged Danish blind score on the next geometry-admitted IW2 group."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer
from scipy.signal import fftconvolve
from shapely.geometry import Point, box
from shapely.ops import transform, unary_union


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "denmark_april_iw2_focused_reference"), str(ROOT / "denmark_april_iw2_geometry")]
from blind_support_search import grids, rd_peak_scores, save, suppress
from measure_iw2 import geo, group, production, src
from official_reference import read_tracks
from rd_visibility import peak_regions


GRID = ROOT / "denmark_other_iw2_admission" / "grid30_500_common_minus6.json"
GRID_SHA = "477f71b50b4e51b3c40fcd81d55d7f0ecba8707b40dd4926539615baa4f351a6"
META = ("05b1671ffe00a1aa90a8171b861f199c31f9f716ca45b8fcbea5e22c1242be8a",
        "9a5bf45f39c3fbe08fa0d0430f3a69049b9dba0ff0045dcb497a3a06a3ff81b2")
LAST_FIRST = ("2024-04-03T05:25:02.265312+00:00", "2024-04-03T05:25:02.308708+00:00")
REGISTERED = ROOT / "denmark_april_iw2_geometry" / "geometry.json"


def acquire():
    with ThreadPoolExecutor(max_workers=2) as pool:
        observed = pool.submit(group, 30, META)
        calibrated = pool.submit(production)
        native, _, receipts = observed.result()
        source = calibrated.result()
    exact_times = tuple(src.iso(t) for t in native["time"][[0, -1]])
    if exact_times != LAST_FIRST or native["row_range"] != (695, 759):
        raise ValueError("Packet aperture differs from the independent group-30 admission")
    if native["header"]["rank"] != source["rank"] or abs(native["header"]["pri"] - source["pri"]) > 1e-12:
        raise ValueError("Packet timing differs from the public production calibration")
    reference_receipts = json.loads(REGISTERED.read_bytes())["receipts"]
    expected = {(item["url"], item["bytes"]): item["sha256"] for item in reference_receipts}
    if any(expected.get((i["url"], i["bytes"])) != i["sha256"] for i in source["receipts"]):
        raise ValueError("Changed production calibration bytes")
    window = geo.prepare(native, source)
    header = native["header"]
    n = window["processing"]["reference_chirp_samples"]
    t = np.arange(n) / geo.FS
    chirp = np.exp(2j * np.pi * (header["tx_pulse_start_freq"] * t + .5 * header["tx_ramp_rate"] * t**2))
    rc = fftconvolve(native["iq"].astype(np.complex128), chirp[None, ::-1].conj() / np.sqrt(n), axes=1, mode="valid")
    rd = np.fft.fftshift(np.fft.fft(rc * np.hanning(len(rc))[:, None], axis=0, norm="ortho"), axes=0)
    echo = [i for i in receipts if i["data_class"] == "echo"]
    if len(echo) != 16 or list(rd.shape) != window["processing"]["rd_shape"]:
        raise ValueError("Incomplete waveform processing")
    return source, window, np.abs(rd)**2, echo, exact_times, float(np.mean(native["time"][[0, -1]]))


def replay(archive, output, diagnostic=None):
    points, grid_hash = grids(GRID, parent_count=24)
    if grid_hash != GRID_SHA:
        raise ValueError("Changed group-30 geometry")
    source, window, power, echo, times, center = acquire()
    backward = Transformer.from_crs(6933, 4326, always_xy=True)
    ground = np.stack(Transformer.from_crs(6933, 32633, always_xy=True).transform(*points.T), axis=-1)
    target = geo.xyz(*backward.transform(*points.T))
    transmit = window["tx_time"]
    centered = transmit - np.mean(transmit)
    path, _ = geo.two_way(source["orbit"], target, transmit)
    frequency = -2 * source["carrier"] / geo.C * ((path @ centered) / np.dot(centered, centered))
    ids, scores, supported = rd_peak_scores(power, frequency, np.mean(path, axis=1), 1 / window["prf"],
                                            window["nominal_r0"], geo.C / (2 * geo.FS))
    chosen = suppress(points, ground, ids, scores)
    lock_path = output.with_name(output.stem + "_lock.json")
    save(lock_path, dict(group=30, physical_parent_area_km2=6.0, grid_step_m=50, programmed_cells=len(points),
                         range_supported_cells=supported, range_score_grid_area_km2=supported * .0025,
                         above_fixed_rule=len(ids), distinct_alarms_240m=len(chosen), grid_sha256=grid_hash,
                         first_last_pulse_utc=times, rd_shape=list(power.shape),
                         echo_object_sha256=[i["sha256"] for i in echo], waveform_bytes=sum(i["bytes"] for i in echo),
                         metadata_sha256=META, ais_loaded_for_proposals=False,
                         score_commitment_sha256=sha256(np.asarray(chosen, dtype="<i4").tobytes()
                         + ids.astype("<i4").tobytes() + scores.astype("<f8").tobytes()).hexdigest()))
    centers = json.loads(GRID.read_bytes())["centers_6933"]
    support = unary_union([box(e-250, n-250, e+250, n+250) for e, n in centers])
    utc = src.EPOCH.timestamp() + center
    tracks, receipt, position_at = read_tracks(ROOT, transform(backward.transform, support), None, archive,
                                               burst=30, center=utc)
    to_equal_area = Transformer.from_crs(4326, 6933, always_xy=True)
    to_metric = Transformer.from_crs(4326, 32633, always_xy=True)
    matched_refs = []
    for track in tracks.values():
        position, _ = position_at(track, utc, 30)
        if position and support.covers(Point(to_equal_area.transform(*position))):
            matched_refs.append(position)
    if len(matched_refs) != 1:
        raise ValueError("The geometry-admitted single AIS reference did not reproduce")
    position, = matched_refs
    separation = np.linalg.norm(ground - np.asarray(to_metric.transform(*position)), axis=1)
    nearest = min((float(separation[i]) for i in chosen), default=None)
    save(output, dict(group=30, reports=len(chosen), ais_reference_count=1, nearest_report_m=nearest,
                      primary_radius_m=200, official_csv_crc32=receipt["crc32_of_public_csv"],
                      match_by_radius_m={r: int(nearest is not None and nearest <= r) for r in (120, 200, 240)},
                      blind_lock_sha256=sha256(lock_path.read_bytes()).hexdigest(),
                      complete_ship_truth=False, independent_acquisition=False, formal_engineering_scored=False))
    if diagnostic is not None:
        target_path, _ = geo.two_way(source["orbit"], geo.xyz(*position), transmit)
        range_index = (np.mean(target_path) - window["nominal_r0"]) * 2 * geo.FS / geo.C
        target_frequency = -2 * source["carrier"] / geo.C * np.dot(target_path, centered) / np.dot(centered, centered)
        save(diagnostic, dict(group=30, after_locked_association=True, nearest_grid_cell_m=float(np.min(separation)),
                              nearest_passing_cell_before_suppression_m=float(np.min(separation[ids])) if len(ids) else None,
                              passing_before_suppression_within_primary_radius=int(np.sum(separation[ids] <= 200)),
                              known_location_static_comparison=peak_regions(power, range_index, target_frequency, window["prf"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official_archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--diagnostic", type=Path)
    args = parser.parse_args()
    replay(args.official_archive, args.output, args.diagnostic)
