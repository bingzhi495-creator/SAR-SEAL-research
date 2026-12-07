"""Project independent ferry evidence into bounded native receive-window support."""

from argparse import ArgumentParser
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import runpy
from xml.etree import ElementTree as ET

import numpy as np
from pyproj import Transformer
import requests
from time import sleep
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
NATIVE = runpy.run_path(str(PUBLIC / "horten_moss_311802_native_transform/study.py"))
REFERENCES = runpy.run_path(str(PUBLIC / "horten_moss_iw311802_position_interface/position_interface.py"))
C = NATIVE["c"]
S3 = "https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_RESORB/"
ORBIT_NAMES = (
    "S1D_OPER_AUX_RESORB_OPOD_20261206T202855_V20261206T163729_20261206T201409.EOF",
    "S1D_OPER_AUX_RESORB_OPOD_20261206T201812_V20261206T163729_20261206T195839.EOF",
)
UTC_START, UTC_STOP = map(datetime.fromisoformat, NATIVE["MATCHED"]["utc"])
EPOCH = UTC_START.replace(minute=0, second=0, microsecond=0)
ECEF = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
SUPPRESSION_S = 320 / (8 * C.F_REF)
MARGIN_M = 200
# Values from the exact 24FB IW1/VH annotation and its manifest-selected AUX_INS.
REFERENCE_REPLICA_DELAY_S = 0.4336738e-6
SWST_BIAS_S = -6.4576909e-9
RADIUS = 128


def tsec(value):
    return (value - EPOCH).total_seconds()


def orbit(name):
    url = S3 + name
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=(8, 19), auth=lambda r: r) as reply:
                reply.raise_for_status()
                body = reply.raw.read(1_000_001)
            break
        except requests.RequestException:
            if attempt == 2:
                raise
            sleep(1 + attempt)
    if len(body) > 1_000_000:
        raise ValueError("Orbit metadata exceeds bounded acquisition")
    tree = ET.fromstring(body)
    if (tree.findtext(".//Mission"), tree.findtext(".//Ref_Frame")) != ("Sentinel-1D", "EARTH_FIXED"):
        raise ValueError("Incorrect spacecraft or coordinates")
    rows = tree.findall(".//OSV")
    nearest = [(tsec(datetime.fromisoformat(r.findtext("UTC").removeprefix("UTC=") + "+00:00")), r) for r in rows]
    nearest = [(t,r) for t,r in nearest if abs(t - tsec(UTC_START)) <= 180]
    times = np.array([t for t,_ in nearest])
    vectors = np.array([[float(r.findtext(k)) for k in ("X", "Y", "Z", "VX", "VY", "VZ")] for _,r in nearest])
    if len(times) < 8 or times[0] > tsec(UTC_START) - 60 or times[-1] < tsec(UTC_STOP) + 60:
        raise ValueError("Orbit states do not bracket the acquisition")
    if not np.isfinite(vectors).all() or any(np.diff(times) <= 0):
        raise ValueError("Invalid orbit state vector ordering")
    curve = CubicHermiteSpline(times, vectors[:, :3], vectors[:, 3:], axis=0, extrapolate=False)
    return curve, {"url": url, "metadata_bytes": len(body), "sha256": sha256(body).hexdigest(),
                   "num_total_osv": len(rows), "num_local_osv": len(times)}


def native_input():
    plan = NATIVE["MATCHED"]
    raw, span = NATIVE["retrieve"](plan)
    verified = NATIVE["analyze"](raw, plan)
    rows, packets = NATIVE["envelopes"](raw)
    constant = lambda key: NATIVE["invariant"](rows, key)
    q = constant(C.NUM_QUADS_FIELD_NAME)
    fs, n = verified["native_sampling_hz"], verified["reference_pulse_samples"]
    pri, rank, swst = map(constant, [C.PRI_FIELD_NAME, C.RANK_FIELD_NAME, C.SWST_FIELD_NAME])
    tt = np.arange(n) / fs
    rate, initial = map(constant, [C.TX_RAMP_RATE_FIELD_NAME, C.TX_PULSE_START_FREQ_FIELD_NAME])
    chirp = np.exp(2j * np.pi * (initial * tt + rate * tt**2 / 2)) / np.sqrt(n)
    iq = np.asarray(NATIVE["decoder"].decode_batched_fdbaq_packets(packets, q), dtype=np.complex128)
    receive_times = [NATIVE["GPS_EPOCH"] + timedelta(
        seconds=row[C.COARSE_TIME_FIELD_NAME] - 18 + row[C.FINE_TIME_FIELD_NAME]) for row in rows]
    data = {"bytes": len(raw), "content_range": span, "science_sha256": plan["sha256"],
            "rank": rank, "swst_s": swst, "pri_s": pri,
            "pulse_count": len(receive_times), "first_middle_control_column": verified["first_valid_control_sample_index"],
            "sample_spacing_m": verified["slant_range_sample_spacing_m"], "pulse_width": n,
            "center_window_columns": [int(verified["first_valid_control_sample_index"]),
                                      int(verified["first_valid_control_sample_index"]) + 511]}
    return receive_times, iq, chirp, data


def two_way(position, tx_time, orbit_curve):
    transmit = orbit_curve(tx_time)
    outgoing = np.linalg.norm(position - transmit, axis=1)
    travel = 2 * outgoing / C.SPEED_OF_LIGHT_MPS
    for _ in range(4):
        receive = orbit_curve(tx_time + travel)
        incoming = np.linalg.norm(position - receive, axis=1)
        travel = (outgoing + incoming) / C.SPEED_OF_LIGHT_MPS
    return C.SPEED_OF_LIGHT_MPS * travel / 2


def describe(x):
    return [float(v) for v in np.quantile(x, [0, .5, 1])]


def entire_track_fit(interval, lo, hi):
    return bool(np.min(interval) >= lo and np.max(interval) <= hi)


def slc_geometry(curve):
    source = runpy.run_path(str(PUBLIC / "horten_moss_slc_annotation_geometry/probe.py"))
    roots, receipts = source["read_annotations"]("24FB", ("VH",))
    root = roots["VH"]
    chart = source["selected"](root)
    if chart is None or chart["absolute_id"] != 12428263:
        raise ValueError("Exact focused radar annotation absent")
    image = root.find("./imageAnnotation/imageInformation")
    spacing = float(image.findtext("rangePixelSpacing"))
    step = float(image.findtext("azimuthTimeInterval"))
    origin = float(image.findtext("slantRangeTime")) * C.SPEED_OF_LIGHT_MPS / 2
    rows = source["orbit_vectors"](root)
    times = np.asarray([tsec(row[0]) for row in rows])
    frame = {row[1] for row in rows}
    if frame != {"Earth Fixed"} and frame != {"EARTH_FIXED"}:
        raise ValueError(f"Unexpected SLC reference frames: {frame}")
    own_orbit = CubicHermiteSpline(times, [row[2] for row in rows], [row[3] for row in rows], axis=0, extrapolate=False)
    used = [x for x in times if abs(x-tsec(UTC_START)) <= 40]
    scene_diff = describe([np.linalg.norm(own_orbit(x) - curve(x)) for x in used])
    target = tsec(chart["first_zero_doppler"])
    return {"chart": chart, "orbit": own_orbit, "target": target, "spacing": spacing, "interval": step,
            "origin": origin, "public_receipts": receipts, "slc_vs_resorb_40s_osv_m": scene_diff}


def slc_project(geometry, point, curve):
    first = geometry["target"]
    step = geometry["interval"]
    bracket = [first - .5, first + (geometry["chart"]["height"] - 1) * step + .5]
    closest = brentq(lambda x: (curve(x) - point) @ curve(x, 1), *bracket)
    distance = np.linalg.norm(curve(closest) - point)
    line = (closest - first) / step
    column = (distance - geometry["origin"]) / geometry["spacing"]
    row = int(round(line))
    support = False
    chart = geometry["chart"]
    if 0 <= row < chart["height"]:
        lo, hi = chart["first_valid_sample"][row], chart["last_valid_sample"][row]
        support = lo >= 0 and lo <= column <= hi
    return line, column, support


def projection_summary(rows, iq, chirp, instrument, curves, slc=None):
    receive = np.array([tsec(t) for t in rows])
    commanded = instrument["pri_s"] * instrument["rank"] + instrument["swst_s"]
    both_transmit = (receive - commanded, receive - instrument["pri_s"] * instrument["rank"])
    delays = (commanded, commanded + SUPPRESSION_S,
              commanded + SUPPRESSION_S - REFERENCE_REPLICA_DELAY_S - SWST_BIAS_S)
    origins = tuple(delay * C.SPEED_OF_LIGHT_MPS / 2 for delay in delays)
    spacing, n = instrument["sample_spacing_m"], instrument["pulse_width"]
    prior_control = instrument["center_window_columns"]
    n_out = iq.shape[1] - n + 1
    geometry = []
    full = None

    def point_to_range(resolve):
        nonlocal full
        ll = np.array([resolve(t) for t in rows])
        ecef_at = {height: np.array(ECEF.transform(ll[:, 0], ll[:, 1], np.full(len(ll), height))).T
                   for height in (-25, 0, 25)}
        hypotheses = [two_way(ecef_at[h], tx, curve)
                      for curve in curves for tx in both_transmit for h in (-25, 0, 25)]
        primary_range = hypotheses[1]
        central_columns = (primary_range - origins[1]) / spacing
        zero_suppression = (primary_range - origins[0]) / spacing
        expanded = np.array([(h - origin) / spacing for h in hypotheses for origin in origins])
        buffer = MARGIN_M / spacing
        support = entire_track_fit(expanded, 1 + buffer, n_out - 2 - buffer)
        center_support = entire_track_fit(central_columns, *prior_control)
        measure = {
            "inside_existing_512_control": center_support,
            "all_branches_full_window_margin": support,
            "distance_to_existing_control_in_bins": float(np.maximum(
                np.maximum(prior_control[0] - central_columns, central_columns - prior_control[1]), 0).min()),
            "packet_alternate_tx_range_diff_m": float(np.max(np.abs(hypotheses[1] - hypotheses[4]))),
            "alternate_orbit_range_diff_m": float(np.max(np.abs(hypotheses[1] - hypotheses[7]))),
            "height_bracket_range_span_m": float(np.max(np.abs(hypotheses[2] - hypotheses[0]))),
            "within_aperture_range_drift_m": float(np.ptp(primary_range)),
            "primary_without_suppression_columns_offset": float(np.median(zero_suppression - central_columns)),
            "valid_rd_control_coeffs": 0,
            "raw_pdu_vs_ipf_equivalent_sample_origin_offset_m": abs(origins[1] - origins[2]),
            "slc_both_orbit_valid": False,
            "slc_resorb_vs_annotation_column_delta": 0.0,
            "slc_resorb_vs_annotation_line_delta": 0.0,
        }
        if slc is not None:
            representative = ecef_at[0][len(rows) // 2]
            left = slc_project(slc, representative, curves[0])
            right = slc_project(slc, representative, slc["orbit"])
            measure["slc_both_orbit_valid"] = bool(left[2] and right[2])
            measure["slc_resorb_vs_annotation_line_delta"] = abs(left[0] - right[0])
            measure["slc_resorb_vs_annotation_column_delta"] = abs(left[1] - right[1])
        if support and not center_support:
            if full is None:
                full = fftconvolve(iq, chirp[None, ::-1].conj(), mode="valid", axes=1)
            # These are geometry-only columns, fixed before any interpretation of received strength.
            column = int(round(float(np.median(central_columns))))
            focused_range = full[:, column - RADIUS:column + RADIUS + 1]
            rd = np.fft.fftshift(np.fft.fft(focused_range * np.hanning(len(rows))[:, None], axis=0, norm="ortho"), axes=0)
            if rd.shape != (len(rows), 2 * RADIUS + 1) or not np.isfinite(rd).all() or not (abs(rd) > 0).all():
                raise ValueError("Geometry-projected window failed full measured aperture checks")
            measure["valid_rd_control_coeffs"] = int(rd.size)
        geometry.append(measure)

    reference_receipt = REFERENCES["apply_to_311802"](point_to_range)
    if len(geometry) != 3:
        raise ValueError("Three independent in-memory reference evaluations expected")
    values = {name: describe([row[name] for row in geometry]) for name in (
        "distance_to_existing_control_in_bins", "packet_alternate_tx_range_diff_m",
        "alternate_orbit_range_diff_m", "height_bracket_range_span_m", "within_aperture_range_drift_m",
        "primary_without_suppression_columns_offset", "raw_pdu_vs_ipf_equivalent_sample_origin_offset_m")}
    if slc is not None:
        values["slc_line_delta"] = describe([r["slc_resorb_vs_annotation_line_delta"] for r in geometry])
        values["slc_column_delta"] = describe([r["slc_resorb_vs_annotation_column_delta"] for r in geometry])
    return {"reference_receipt": reference_receipt, "slc_support_with_both_orbits_count":
            sum(r["slc_both_orbit_valid"] for r in geometry) if slc is not None else None,
            "complete_nominal_512_coverage_count":
            sum(r["inside_existing_512_control"] for r in geometry),
            "all_branches_full_window_margin_count": sum(r["all_branches_full_window_margin"] for r in geometry),
            "finite_nonzero_reference_projected_rd_total_coefficients": sum(r["valid_rd_control_coeffs"] for r in geometry),
            "diagnostic_min_median_max": values, "full_available_range_bins": n_out,
            "suppression_s": SUPPRESSION_S, "conservative_diagnostic_margin_m": MARGIN_M,
            "raw_and_production_range_origins_m": {"commanded_start": origins[0], "pdu_first_sample": origins[1],
                                                   "ipf_equivalent": origins[2]},
            "coordinates_or_identities_written": 0}


def main(output, with_slc):
    states, records = zip(*(orbit(name) for name in ORBIT_NAMES))
    times, iq, chirp, header = native_input()
    slc = slc_geometry(states[0]) if with_slc else None
    basis = projection_summary(times, iq, chirp, header, states, slc)
    slc_receipt = {"annotation_read": slc["public_receipts"], "slc_vs_resorb_40s_osv_m":
                   slc["slc_vs_resorb_40s_osv_m"]} if slc is not None else None
    checksum = sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()
    report = {"native_control": header, "public_orbit_receipts": records,
              "projection": basis, "protocol_sha256": checksum, "slc_geometry": slc_receipt,
              "slc_addendum_sha256": sha256((HERE/"SLC_CHECK_ZH.md").read_bytes()).hexdigest() if with_slc else None,
              "antenna_support_or_scatterer_attribution_verified": False,
              "independent_full_water_census_score_km2": 0}
    raw = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    output.write_bytes(raw)
    print(sha256(raw).hexdigest())


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--with-slc", action="store_true")
    args = p.parse_args()
    main(args.output, args.with_slc)
