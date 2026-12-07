"""Compare matched native radar energy at independent positions and equal controls."""

from argparse import ArgumentParser
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import runpy
from time import sleep

import numpy as np
from scipy.signal import fftconvolve
from requests import RequestException

HERE = Path(__file__).resolve().parent
P = runpy.run_path(str(HERE.parent / "horten_moss_311802_projected_support" / "study.py"))
C = P["C"]
FOOTPRINT = np.arange(-16, 17)
RANGE_CONTROLS = (-128, -96, 96, 128)
DOPPLER_CONTROLS = (-4, 4)


def remove_geometry_phase(samples, ranges, wavelength):
    reference = ranges[len(ranges) // 2]
    phase = np.exp((4j * np.pi / wavelength) * (ranges - reference))
    taper = np.hanning(len(ranges))
    return np.fft.fftshift(np.fft.fft(samples * (taper * phase)[:, None], axis=0, norm="ortho"), axes=0)


def verify_sign_and_periodicity():
    pulse_count = 32
    k = np.arange(pulse_count)
    wavelength = C.TX_WAVELENGTH_M
    ranges = 800_000 + 0.123 * k + 0.0001 * k**2
    signal = np.exp((-4j * np.pi / wavelength) * (ranges - ranges[pulse_count // 2]))
    synthetic = np.column_stack([signal, signal * np.exp(2j * np.pi * (pulse_count + 4) * k / pulse_count)])
    peak = np.argmax(np.abs(remove_geometry_phase(synthetic, ranges, wavelength)), axis=0)
    if peak.tolist() != [pulse_count // 2, pulse_count // 2 + 4]:
        raise ValueError("Synthetic phase sign or folded residual check failed")


def interpolate_track(iq, track):
    low = np.floor(track).astype(int)
    frac = track - low
    if np.any(low < 0) or np.any(low + 1 >= iq.shape[1]):
        raise ValueError("At least one control or reference is outside valid measured support")
    rows = np.arange(iq.shape[0])[:, None]
    return iq[rows, low] * (1 - frac) + iq[rows, low + 1] * frac


def window_power(spectrum, offset):
    center = len(spectrum) // 2 + offset
    return float(np.mean(np.abs(spectrum[center - 1 : center + 2]) ** 2))


def compare(iq, track, ranges):
    def at_offset(offset):
        columns = track[:, None] + FOOTPRINT[None, :] + offset
        return remove_geometry_phase(interpolate_track(iq, columns), ranges, C.TX_WAVELENGTH_M)

    main = at_offset(0)
    target = window_power(main, 0)
    same_frequency = [window_power(at_offset(offset), 0) for offset in RANGE_CONTROLS]
    same_range = [window_power(main, offset) for offset in DOPPLER_CONTROLS]
    if min(target, *same_frequency, *same_range) <= 0:
        raise ValueError("No measurable power in one or more comparison windows")
    return (
        float(10 * np.log10(target / np.median(same_frequency))),
        float(10 * np.log10(target / np.median(same_range))),
        target > max(same_frequency + same_range),
    )


def read_pinned_pulses():
    # Use the existing exact-range and digest validation. A query key changes
    # cache lookup for the same object after transient range failures.
    reader = P["NATIVE"]["retrieve"]
    namespace = reader.__globals__
    original_url = namespace["URL"]
    try:
        for attempt, suffix in enumerate(("", "?raw_read=77067427", "", "?raw_read=77067427")):
            namespace["URL"] = original_url + suffix
            try:
                return P["native_input"]()
            except ValueError as error:
                if str(error) != "Unexpected public range response" or attempt == 3:
                    raise
            except RequestException:
                if attempt == 3:
                    raise
            sleep(attempt + 1)
    finally:
        namespace["URL"] = original_url


def main(output, verify_only):
    verify_sign_and_periodicity()
    if verify_only:
        print("phase_check_ok")
        return
    time_tags, raw_iq, chirp, header = read_pinned_pulses()
    orbit, orbit_receipt = P["orbit"](P["ORBIT_NAMES"][0])
    if len(time_tags) != 32:
        raise ValueError("The protocol requires exactly 32 pulses")
    middle_index = len(time_tags) // 2
    deltas = (np.arange(len(time_tags)) - middle_index) * header["pri_s"]
    center = time_tags[middle_index]
    pulse_dates = [center + timedelta(seconds=float(delta)) for delta in deltas]
    clock_error = max(abs((a - b).total_seconds()) for a, b in zip(pulse_dates, time_tags))
    clock_tolerance = 2**-16 + 1e-6  # SPPDU fine-time tick plus datetime rounding.
    if clock_error > clock_tolerance:
        raise ValueError("Actual packet time sequence departs from the fixed PRI reconstruction")
    delay = header["rank"] * header["pri_s"] + header["swst_s"]
    transmit_clock = P["tsec"](center) + deltas - delay
    raw_s = delay + P["SUPPRESSION_S"]
    ipf_s = raw_s - P["REFERENCE_REPLICA_DELAY_S"] - P["SWST_BIAS_S"]
    origins_m = {"pdu": raw_s * C.SPEED_OF_LIGHT_MPS / 2, "ipf_equivalent": ipf_s * C.SPEED_OF_LIGHT_MPS / 2}

    range_paths = []
    def geometry(resolve):
        ll = np.asarray([resolve(value) for value in pulse_dates])
        ecef = np.asarray(P["ECEF"].transform(ll[:, 0], ll[:, 1], np.zeros(len(ll)))).T
        range_paths.append(P["two_way"](ecef, transmit_clock, orbit))

    reference_receipt = P["REFERENCES"]["apply_to_311802"](geometry)
    if len(range_paths) != 3:
        raise ValueError("Exactly three independent geometry tracks expected")
    distance = header["sample_spacing_m"]
    for i, first in enumerate(range_paths):
        for j, second in enumerate(range_paths):
            separation = (second - first) / distance
            if i != j and any(np.min(np.abs(separation - offset)) <= 17 for offset in RANGE_CONTROLS):
                raise ValueError("An independent position overlaps a fixed same-frequency control")

    compressed = fftconvolve(raw_iq, chirp[None, ::-1].conj(), mode="valid", axes=1)
    if not np.isfinite(compressed).all():
        raise ValueError("Invalid range-compressed IQ")
    outcomes = {}
    for name, origin in origins_m.items():
        observations = [compare(compressed, (ranges - origin) / distance, ranges) for ranges in range_paths]
        same_frequency, same_range, all_controls = zip(*observations)
        outcomes[name] = {
            "power_ratio_vs_same_frequency_min_median_max_db": P["describe"](same_frequency),
            "power_ratio_vs_same_range_min_median_max_db": P["describe"](same_range),
            "both_control_medians_exceeded": sum(a > 0 and b > 0 for a, b in zip(same_frequency, same_range)),
            "all_six_controls_exceeded": sum(all_controls),
        }

    result = {
        "raw_native": header,
        "orbit_receipt": orbit_receipt,
        "reference_receipt": reference_receipt,
        "reference_count": len(range_paths),
        "same_size_controls_per_reference": 6,
        "origin_m": origins_m,
        "prf_hz": 1 / header["pri_s"],
        "folded_doppler_bin_width_hz": 1 / (len(time_tags) * header["pri_s"]),
        "max_pri_vs_packet_utc_error_s": clock_error,
        "packet_utc_clock_tolerance_s": clock_tolerance,
        "valid_range_count": compressed.shape[1],
        "outcomes": outcomes,
        "protocol_sha256": sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        "synthetic_phase_check": "passed",
        "identity_or_coordinates_written": 0,
        "full_water_independent_scoring_km2": 0,
    }
    body = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    output.write_bytes(body)
    print(body.decode())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    main(args.output, args.verify_only)
