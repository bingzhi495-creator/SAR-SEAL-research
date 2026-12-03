"""Read one geometry-selected, bounded native RD window from a public Borneo Level-0 burst."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import re
from xml.etree import ElementTree

import numpy as np
from pypdf import PdfReader
import requests
from scipy.interpolate import CubicHermiteSpline
from scipy.signal import fftconvolve
from shapely import box, covers, intersection, make_valid
from shapely.geometry import Point, Polygon, shape
import zstandard


HERE = Path(__file__).resolve().parent
PRODUCT = "s1a-iw-raw-s-vh-20240813t220557-20240813t220629-055200-06ba72.zarr"
BURST = "G3196269247-ASF"
DATASET = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/"
ECHO = DATASET + f"resolve/{PRODUCT}/burst_28/"
TREE = f"https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree/{PRODUCT}/burst_28/echo/c/0"
ORBIT = ("https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/"
         "S1A_OPER_AUX_POEORB_OPOD_20240902T070630_V20240812T225942_20240814T005942.EOF")
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
CHART = "https://hydro.gov.my/index.php/list-of-jd-download"
SOURCE_CAP = 4_000_000
PREFIX = 545_000
COUNT = 64
MAX_COLUMNS = 9
DELAY_GUARD_M = 1000
SEA_GUARD_DEG = .003
GRID_DEG = .005
C = 299792458.
GPS_EPOCH = datetime(1980, 1, 6, tzinfo=timezone.utc)
OCEAN_SHA256 = "f9696a1337c746a0f6c8c13bc60d0f230d2ef8d105198d5657726c8f8e763fc2"


class Reader(requests.Session):
    def __init__(self):
        super().__init__()
        self.auth = lambda request: request
        self.total = 0

    def rebuild_auth(self, request, response):
        request.headers.pop("Authorization", None)

    def fetch(self, url, cap, *, params=None, span=None, exact=None):
        cap = min(cap, SOURCE_CAP - self.total)
        if cap < 1 or (span and span[1] - span[0] + 1 > cap):
            raise ValueError("Application-body byte ceiling reached")
        headers = {"Accept-Encoding": "identity"}
        if span:
            headers["Range"] = f"bytes={span[0]}-{span[1]}"
        with self.get(url, params=params, headers=headers, stream=True, timeout=(8, 22)) as response:
            response.raise_for_status()
            length = response.headers.get("Content-Length")
            if length is not None and int(length) > cap:
                raise ValueError("Unexpected Content-Length")
            result = {"http_status": response.status_code}
            if span:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if response.status_code != 206 or not match or tuple(map(int, match.groups()[:2])) != span:
                    raise ValueError("Unverified Content-Range")
                result["range"] = list(span)
                result["object_bytes"] = int(match[3])
                exact = span[1] - span[0] + 1
            elif response.status_code != 200:
                raise ValueError("No exact full-object response")
            body = response.raw.read(exact if exact is not None else cap)
            self.total += len(body)
            if ((exact is not None and len(body) != exact)
                    or (length is not None and len(body) != int(length))
                    or (length is None and exact is None and len(body) == cap)):
                raise ValueError("Incomplete or oversized public object")
        return body, result | {"body_bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}


def stamp(packet):
    return GPS_EPOCH + timedelta(seconds=packet["coarse_time"] - 18, microseconds=packet["fine_time"] * 1e6)


def packets(reader):
    body, record = reader.fetch(ECHO + f"zarr.json?instrument_prefix={PREFIX}", PREFIX, span=(0, PREFIX - 1))
    text = body.decode("ascii")
    decoder = json.JSONDecoder()
    recognised = list(re.finditer(r'\{\s*"packet_version_number"', text))
    headers = [decoder.raw_decode(text, match.start())[0] for match in recognised[:COUNT]]
    if len(headers) != COUNT:
        raise ValueError("Range did not contain the complete fixed pulse segment")
    tx = headers[0]
    fields = ("swath_number", "range_decimation", "samples_per_line", "tx_pulse_start_freq",
              "tx_ramp_rate", "tx_pulse_length", "rank", "pri", "swst", "rx_channel_id")
    for index, packet in enumerate(headers):
        if (any(packet[field] != tx[field] for field in fields) or packet["pri_count"] != tx["pri_count"] + index
                or packet["error_flag"] or not packet["sync_marker_valid"] or packet["signal_type_name"] != "echo"):
            raise ValueError("Pulses are discontinuous or incompatible")
    times = [stamp(packet) for packet in headers]
    timing_us = 1e6 * np.max(np.abs(np.array([(t - times[0]).total_seconds() for t in times])
                                     - np.arange(COUNT) * tx["pri"]))
    if timing_us > 20 or tx["swath_number"] != 11 or tx["range_decimation"] != 11:
        raise ValueError("Unexpected clock or receiver")
    return tx, times, record | {"max_packet_clock_residual_us": float(timing_us), "pulse_count": COUNT}


def orbit(reader, times):
    head, a = reader.fetch(ORBIT, 8192, span=(0, 8191))
    if b"<Mission>Sentinel-1A</Mission>" not in head or b"<File_Type>AUX_POEORB</File_Type>" not in head:
        raise ValueError("Orbit identity is incompatible")
    body, b = reader.fetch(ORBIT + "?borneo_utc_bracket=1", 44_001, span=(4116656, 4160656))
    if a["object_bytes"] != b["object_bytes"]:
        raise ValueError("Orbit object length changed")
    vectors = [ElementTree.fromstring(raw) for raw in re.findall(rb"<OSV>.*?</OSV>", body, re.S)]
    clocks = [datetime.fromisoformat(v.findtext("UTC")[4:]).replace(tzinfo=timezone.utc) for v in vectors]
    t = np.array([(clock - times[0]).total_seconds() for clock in clocks])
    if (len(t) < 5 or t[0] > -20 or t[-1] < 20
            or any(b - a != timedelta(seconds=10) for a, b in zip(clocks, clocks[1:]))):
        raise ValueError("Orbit state vectors do not strictly bracket the pulses")
    p = np.array([[float(v.findtext(k)) for k in ("X", "Y", "Z")] for v in vectors])
    v = np.array([[float(v.findtext(k)) for k in ("VX", "VY", "VZ")] for v in vectors])
    spline = CubicHermiteSpline(t, p, v)
    local = np.array([(dt - times[0]).total_seconds() for dt in times])
    indices = np.searchsorted(t, local)
    t0, t1 = t[indices - 1], t[indices]
    f = (local - t0) / (t1 - t0)
    u = f[:, None]
    d = (t1 - t0)[:, None]
    direct = ((2*u**3 - 3*u**2 + 1)*p[indices - 1] + (u**3 - 2*u**2 + u)*d*v[indices - 1]
              + (-2*u**3 + 3*u**2)*p[indices] + (u**3 - u**2)*d*v[indices])
    checked = float(np.max(np.linalg.norm(spline(local) - direct, axis=1)))
    if checked >= 1e-6:
        raise ValueError("Independent orbit interpolation check failed")
    return spline(local), spline(local, 1), {"header": a, "state_vectors": b, "count": len(t),
        "separate_scalar_formula_max_position_difference_m": checked}


def ecef(xy):
    lon, lat = np.deg2rad(xy.T)
    a, eccentricity_sq = 6378137., .00669437999014
    n = a / np.sqrt(1 - eccentricity_sq * np.sin(lat)**2)
    return np.column_stack((n*np.cos(lat)*np.cos(lon), n*np.cos(lat)*np.sin(lon),
                            n*(1-eccentricity_sq)*np.sin(lat)))


def bounds(xy, orbit_xyz, spacing, origin, guard, chirp):
    xyz = ecef(xy)
    ranges = np.linalg.norm(xyz[:, None] - orbit_xyz[None, :], axis=-1)
    lag_min = np.floor((ranges.min(axis=-1) - guard - origin) / spacing).astype(int)
    lag_max = np.ceil((ranges.max(axis=-1) + guard - origin) / spacing).astype(int)
    return xyz, lag_min, lag_max, lag_max + chirp - 1


def nominated_cells(footprint, ocean):
    marine = intersection(footprint, ocean).buffer(-SEA_GUARD_DEG)
    west, south, east, north = polygon_extent = marine.bounds
    if not np.isfinite(polygon_extent).all():
        raise ValueError("Burst has no usable nominal sea geometry")
    lon = np.arange(np.ceil(west / GRID_DEG) * GRID_DEG, east, GRID_DEG)
    lat = np.arange(np.ceil(south / GRID_DEG) * GRID_DEG, north, GRID_DEG)
    xy = np.stack(np.meshgrid(lon, lat), axis=-1).reshape(-1, 2)
    x, y = xy.T
    half = GRID_DEG / 2
    return xy[covers(marine, box(x - half, y - half, x + half, y + half))]


def plan(footprint, ocean, xyz, velocity, available, spacing, origin, chirp, offset, width):
    xy = nominated_cells(footprint, ocean)
    # 402 m covers every corner of a 0.005 degree square near latitude 5 deg.
    ground, low, high, end = bounds(xy, xyz, spacing, origin, DELAY_GUARD_M + 402, chirp)
    dot0 = (ground - xyz[0]) @ velocity[0]
    dot1 = (ground - xyz[-1]) @ velocity[-1]
    exact_window_zero = (dot0 >= 0) & (dot1 <= 0)
    near_zero = np.abs((dot0 + dot1) / 2) / np.linalg.norm(velocity, axis=1).mean() <= 1750
    inside = (low >= 0) & (end < width)
    choices = []
    for left in sorted(available):
        for right in sorted(available):
            columns = range(left, right + 1)
            if not 0 < len(columns) <= MAX_COLUMNS or not all(c in available for c in columns):
                continue
            selected = inside & (low >= left * offset) & (end < (right + 1) * offset)
            cost = sum(available[c] for c in columns)
            # Prefer that actual 64-pulse window's independently projected zero-Doppler centres.
            merit = (int(np.count_nonzero(selected & exact_window_zero)),
                     int(np.count_nonzero(selected & near_zero)), int(np.count_nonzero(selected)), -cost, -left)
            choices.append((merit, columns, selected, cost))
    merit, columns, selected, cost = max(choices, key=lambda x:x[0])
    if merit[2] == 0:
        raise ValueError("No nominal open-water grid cell had whole range support")
    lo, hi = int(low[selected].min()), int(high[selected].max())
    if list(columns) != list(range(lo // offset, (hi + chirp - 1) // offset + 1)):
        raise ValueError("Planner requested unneeded raw chunks")
    cell_km2 = (111.32 * GRID_DEG)**2 * np.cos(np.deg2rad(xy[selected, 1]))
    return (list(columns), lo, hi, cost,
            {"grid_degrees": GRID_DEG, "coast_and_outline_margin_degrees": SEA_GUARD_DEG,
             "range_model_slack_m": DELAY_GUARD_M, "whole_cell_offset_guard_m": 402,
             "complete_nominal_water_cells": merit[2], "approx_nominal_range_supported_water_km2": float(cell_km2.sum()),
             "whole_water_cell_centres_projected_zero_doppler_in_exact_pulse_window": merit[0],
             "range_only_scope": "nominal ASF SLC polygon and coarse Natural Earth ocean mask, physical range only",
             "nominated_water_cells_before_range_gate": len(xy),
             "sampled_lag_search_inclusive": [lo, hi]})


def fixed_references(reader, footprint, ocean, xyz, velocity, spacing, origin, chirp, lo, hi):
    body, record = reader.fetch(CHART, 570_000, params={"catid":218, "id":84, "m":0, "task":"download.send"})
    page = PdfReader(io.BytesIO(body)).pages[3].extract_text()
    notice = page[page.index("170/2015"):page.index("171/2015")]
    pairs = re.findall(r"\b05[^\d\r\n]+(\d+)['’]\.(\d+)N,\s*114[^\d\r\n]+(\d+)['’]\.(\d+)E", notice)
    points = np.array(list(dict.fromkeys((114+(int(lo)+int(flo)/10**len(flo))/60,
                                        5+(int(la)+int(fla)/10**len(fla))/60) for la,fla,lo,flo in pairs)))
    if len(pairs) != 10 or len(points) != 5 or "WGS 84" not in notice:
        raise ValueError("Independent fixed permanent-facility list changed")
    ground, left, right, _ = bounds(points, xyz, spacing, origin, DELAY_GUARD_M, chirp)
    count = (left >= lo) & (right <= hi)
    dot0, dot1 = (ground - xyz[0]) @ velocity[0], (ground - xyz[-1]) @ velocity[-1]
    return record | {"fixed_charted_facilities": len(points),
                     "inside_nominal_outline": sum(footprint.covers(Point(*xy)) for xy in points),
                     "inside_coarse_ocean_mask": sum(ocean.covers(Point(*xy)) for xy in points),
                     "with_complete_native_range_support": int(count.sum()),
                     "with_range_support_and_zero_doppler_time_in_read_pulses": int((count & (dot0 >= 0) & (dot1 <= 0)).sum()),
                     "qualifier": "Chart-derived fixed civilian infrastructure, geometric aggregates only; no signal/target scoring"}


def transform(raw, tx, chirp, fs):
    t = np.arange(chirp) / fs
    reference = np.exp(2j * np.pi * (tx["tx_pulse_start_freq"] * t + .5 * tx["tx_ramp_rate"] * t**2)) / np.sqrt(chirp)
    rc = fftconvolve(raw, reference[::-1].conj()[None, :], axes=1, mode="valid")
    tapered = rc * np.hanning(COUNT)[:, None]
    rd = np.fft.fftshift(np.fft.fft(tapered, axis=0, norm="ortho"), axes=0)
    last = rc.shape[1] - 1
    sites = [(0, 0), (COUNT - 1, last), (COUNT // 3, last // 2)]
    rc_error = max(abs(rc[i,j] - np.vdot(reference, raw[i,j:j+chirp])) for i,j in sites) / np.abs(rc).max()
    rd_error = max(abs(rd[i,j] - np.dot(np.exp(-2j*np.pi*(i-COUNT//2)*np.arange(COUNT)/COUNT),
                                       tapered[:,j])/np.sqrt(COUNT)) for i,j in sites) / np.abs(rd).max()
    parseval = abs((np.abs(rd)**2).sum() / (np.abs(tapered)**2).sum() - 1)
    if not np.isfinite(rd).all() or not max(rc_error, rd_error, parseval) < 2e-12:
        raise ValueError("Independent native correlation, DFT or energy check failed")
    return {"matrix_shape": list(rd.shape), "doppler_bin_hz": 1 / (COUNT * tx["pri"]),
            "direct_range_correlation_relative_error": float(rc_error), "direct_dft_relative_error": float(rd_error),
            "parseval_relative_error": float(parseval), "finite_nonzero_output_cells": int(np.count_nonzero(rd)),
            "raw_total_cells": int(raw.size), "finite_nonzero_raw_cells": int(np.count_nonzero(raw))}


def run(ocean_path):
    data = ocean_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != OCEAN_SHA256:
        raise ValueError("Natural Earth snapshot checksum disagrees")
    ocean = shape(json.loads(data)["features"][0]["geometry"])
    with Reader() as reader:
        payload, cat = reader.fetch(CMR, 10000, params={"concept_id":BURST})
        (product,) = json.loads(payload)["feed"]["entry"]
        if product["id"] != BURST or "IW2" not in product["title"] or "VH" not in product["title"]:
            raise ValueError("Unexpected SLC catalog row")
        coords = np.array(product["polygons"][0][0].split(), float).reshape(-1, 2)[:, ::-1]
        footprint = make_valid(Polygon(coords))
        ocean = intersection(ocean, box(*footprint.bounds).buffer(.03))
        tx, times, pulse = packets(reader)
        if abs((times[0] - datetime.fromisoformat(product["time_start"].replace("Z","+00:00"))).total_seconds()) > .003:
            raise ValueError("Nominal SLC and raw pulse starts disagree")
        xyz, velocity, orbit_receipt = orbit(reader, times)
        body, meta_receipt = reader.fetch(ECHO + "echo/zarr.json", 4096)
        meta = json.loads(body)
        nrows, width = meta["shape"]
        rows, offset = meta["chunk_grid"]["configuration"]["chunk_shape"]
        if (meta["zarr_format"], meta["data_type"], meta["codecs"][0]["configuration"]["endian"],
                meta["codecs"][1]["name"], rows, tx["samples_per_line"]) != (3, "complex64", "little", "zstd", 97, width):
            raise ValueError("Unsupported measurement encoding")
        payload, inventory = reader.fetch(TREE, 14000, params={"recursive":"false","limit":20})
        size = {int(obj["path"].rsplit("/",1)[-1]): obj["size"] for obj in json.loads(payload)
                if obj["type"] == "file"}
        if set(size) != set(range((width + offset - 1) // offset)):
            raise ValueError("Unexpected public object inventory")
        fs = 4 * 37.53472224e6 * 4 / 11
        spacing, origin = C / (2 * fs), C * (tx["rank"] * tx["pri"] + tx["swst"]) / 2
        chirp = round(fs * tx["tx_pulse_length"])
        cols, lo, hi, expected, geometry = plan(footprint, ocean, xyz, velocity, size, spacing, origin, chirp, offset, width)
        print("Pre-waveform geometry", json.dumps(geometry | {"columns": cols, "expected_chunk_bytes": expected}), flush=True)
        if reader.total + expected + 570000 > SOURCE_CAP:
            raise ValueError("Planned objects and chart exceed the total cap")
        tensors, chunks = [], []
        for col in cols:
            body, item = reader.fetch(ECHO + f"echo/c/0/{col}", size[col], exact=size[col])
            array = zstandard.ZstdDecompressor().decompress(body, max_output_size=8 * rows * offset)
            tensors.append(np.frombuffer(array, dtype="<c8").reshape(rows, offset)[:COUNT])
            chunks.append(item | {"chunk_column": col})
        raw_start = cols[0] * offset
        raw = np.concatenate(tensors, axis=1)[:, lo-raw_start:hi-raw_start+chirp]
        if raw.shape != (COUNT, hi-lo+chirp) or not np.isfinite(raw).all() or not raw.real.any() or not raw.imag.any():
            raise ValueError("Decoded real echo does not fill the planned window")
        rd = transform(raw.astype(np.complex128), tx, chirp, fs)
        print("Native real waveform verified", json.dumps(rd), flush=True)
        fixed = fixed_references(reader, footprint, ocean, xyz, velocity, spacing, origin, chirp, lo, hi)
        print("Independent fixed-facility geometry", json.dumps(fixed), flush=True)
        return {"stage": "verified_public_native_range_compression_and_doppler", "official_slc_burst": product["title"],
                "slc_catalog_id": BURST, "slc_catalogue": cat, "public_zarr": PRODUCT, "swath":"IW2",
                "polarization":"VH", "range_origin_m_uncalibrated": origin, "range_bin_m": spacing, "chirp_samples": chirp,
                "range_sampling_hz": fs, "pulse_utc": [times[0].isoformat(), times[-1].isoformat()],
                "pri_s": tx["pri"], "pulse_headers": pulse, "orbit": orbit_receipt,
                "ocean_sha256": OCEAN_SHA256, "echo_array_shape": [nrows,width], "echo_chunk_shape": [rows,offset],
                "echo_metadata_receipt": meta_receipt, "echo_inventory_receipt": inventory, "chunk_receipts": chunks,
                "nominal_geographic_water_range_support": geometry, "independent_fixed_facility_check": fixed,
                "native_rd": rd, "bytes_all_application_bodies": reader.total, "byte_cap": SOURCE_CAP,
                "bytes_compressed_waveform_objects": expected, "raw_array_written": False,
                "effective_calibrated_detector_search_area_km2": None, "formal_confirmation_scored": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ocean", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "receipt.json")
    args = parser.parse_args()
    result = run(args.ocean)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
