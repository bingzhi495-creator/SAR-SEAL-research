"""Fixed-location RD visibility check using the published April measurement recipe."""

import argparse
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer
from scipy.signal import fftconvolve
from shapely.geometry import Point
from shapely.ops import transform

from official_reference import T, read_tracks, support


SHIFTS = (-256, -192, -128, -64, 64, 128, 192, 256)


def admitted_position(project, grid, official_cache):
    cells, _, _ = support(grid)
    backward = Transformer.from_crs(6933, 4326, always_xy=True)
    tracks, receipt, position_at = read_tracks(project, transform(backward.transform, cells), None, official_cache)
    forward = Transformer.from_crs(4326, 6933, always_xy=True)
    supported = []
    for track in tracks.values():
        pos, _ = position_at(track, T, 30)
        if pos and cells.covers(Point(forward.transform(*pos))):
            supported.append((track, pos))
    if len(supported) != 1:
        raise ValueError("The preregistered one-reference geometry no longer matches")
    track, pos = supported[0]
    stamps = sorted(track)
    index = bisect_left(stamps, T)
    left, right = stamps[index - 1:index + 1]
    first, = track[left]
    last, = track[right]
    return pos, first, last, right - left, receipt


def peak_regions(power, range_index, freq, prf):
    rows = (np.rint((freq / prf + .5) * len(power)).astype(int) + np.arange(-2, 3)) % len(power)
    cols = (np.rint(range_index).astype(int) + np.arange(-18, 19))[None, :] + np.asarray((0, *SHIFTS))[:, None]
    if np.min(cols) < 1 or np.max(cols) >= power.shape[1] - 1:
        raise ValueError("A target or its matched range controls is outside valid RC support")
    peaks = np.asarray([power[np.ix_(rows, c)].max() for c in cols])
    db = float(10 * np.log10(peaks[0] / np.median(peaks[1:])))
    wins = int(np.sum(peaks[0] > peaks[1:]))
    return dict(peak_minus_control_peak_median_db=db, strictly_lower_control_peaks=wins,
                total_controls=len(SHIFTS), fixed_threshold_passed=db >= 8 and wins == len(SHIFTS))


def read_qualified_aperture(project):
    sys.path.insert(0, str(project / "denmark_april_iw2_geometry"))
    from measure_iw2 import geo, group, production

    with ThreadPoolExecutor(max_workers=2) as pool:
        observed = pool.submit(group)
        calibrated = pool.submit(production)
        native, _, echo_receipts = observed.result()
        source = calibrated.result()
    registered = json.loads((project / "denmark_april_iw2_geometry" / "geometry.json").read_bytes())
    expected = {(item["url"], item["bytes"]): item["sha256"] for item in registered["receipts"]}
    reread = echo_receipts + source["receipts"]
    if any(expected.get((item["url"], item["bytes"])) != item["sha256"] for item in reread):
        raise ValueError("The echoed data or production calibration differs from the qualified public geometry")
    window = geo.prepare(native, source)
    h = native["header"]
    chirp_len = window["processing"]["reference_chirp_samples"]
    elapsed = np.arange(chirp_len) / geo.FS
    replica = np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*elapsed + .5*h["tx_ramp_rate"]*elapsed**2))
    replica /= np.sqrt(chirp_len)
    rc = fftconvolve(native["iq"].astype(np.complex128), replica[None, ::-1].conj(), axes=1, mode="valid")
    amplitude = np.fft.fftshift(np.fft.fft(rc * np.hanning(len(rc))[:, None], axis=0, norm="ortho"), axes=0)
    power = np.abs(amplitude)**2
    if list(power.shape) != window["processing"]["rd_shape"]:
        raise ValueError("The RD axes diverge from the preregistered April waveform")
    wave_bytes = sum(item["bytes"] for item in echo_receipts if item["data_class"] == "echo")
    return geo, source, window, power, len(reread), wave_bytes


def run(project, grid, cache, result):
    with ThreadPoolExecutor(max_workers=1) as pool:
        observed = pool.submit(read_qualified_aperture, project)
        pos, first, last, interval, ais_receipt = admitted_position(project, grid, cache)
        geo, source, window, power, reread_count, wave_bytes = observed.result()

    transmit = window["tx_time"]
    orbit = source["orbit"]
    point = geo.xyz(*pos)
    fixed_range, _ = geo.two_way(orbit, point, transmit)
    middle = float(np.mean(transmit))
    fixed_rate, range_mid = np.polyfit(transmit - middle, fixed_range, 1)
    reference_mid = point - orbit(middle + range_mid / geo.C)
    line_of_sight = reference_mid / np.linalg.norm(reference_mid)
    v_radial = float(np.dot((geo.xyz(*last) - geo.xyz(*first)) / interval, line_of_sight))
    fixed_frequency = -2 * source["carrier"] * fixed_rate / geo.C
    shift = -2 * source["carrier"] * v_radial / geo.C
    range_index = (range_mid - window["nominal_r0"]) * 2 * geo.FS / geo.C

    values = {name: peak_regions(power, range_index, fixed_frequency + delta, window["prf"])
              for name, delta in (("stationary", 0), ("ais_radial", shift), ("radial_reversed", -shift))}
    output = dict(reference_count=1, bracket_seconds=interval, archive_crc32=ais_receipt["crc32_of_public_csv"],
                  range_spacing_m=geo.C/(2*geo.FS), frequency_spacing_hz=window["freq_step"],
                  motion_shift_abs_hz=abs(shift), motion_slant_walk_abs_m=abs(v_radial) * float(np.ptp(transmit)),
                  rd_shape=list(power.shape), waveform_bytes=wave_bytes,
                  grid_sha256=sha256(grid.read_bytes()).hexdigest(), comparisons=values,
                  verified_against_prior_public_geometry_items=reread_count,
                  readouts_are_known_location_only=True, independent_detection_scored=False,
                  locations_or_waveform_saved=False)
    result.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("grid", type=Path)
    parser.add_argument("official_cache", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    run(args.project, args.grid, args.official_cache, args.result)
