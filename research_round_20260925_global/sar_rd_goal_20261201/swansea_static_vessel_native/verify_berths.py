"""Check independently archived Swansea berths against one public native IW2 acquisition."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
import requests
from scipy.optimize import brentq
from shapely import make_valid
from shapely.geometry import Point, Polygon
import zstandard


BURST = "G3012741605-ASF"
PARENT = "G1974046750-ASF"
BURST_TITLE = "S1_219393_IW2_20201203T180622_VV_34D7-BURST"
POINTS = np.array([[-3.93941, 51.61574], [-3.939739, 51.615975]])
C = 299_792_458
FS = 4 * 37.53472224e6 * 4 / 11
GROUP = 8
HEADER_INTERVAL = (1_400_000, 1_535_000)
ROWS = (808, 872)
COLUMNS = (11,)
ROW_FIELDS = ("swath_number", "range_decimation", "pri", "rank", "swst",
              "tx_pulse_length", "tx_pulse_start_freq", "tx_ramp_rate", "samples_per_line")
WIKI_FILES = (
    "File:Canning at Swansea - geograph.org.uk - 7000005.jpg",
    "File:Helwick Light Vessel in Swansea Marina - geograph.org.uk - 6879630.jpg",
)
REGISTERS = (
    "https://www.nationalhistoricships.org.uk/register/4/canning",
    "https://www.nationalhistoricships.org.uk/register/137/light-vessel-91-helwick",
    "https://www.nationalhistoricships.org.uk/register/2694/seamark",
)


def load_sources(path):
    spec = importlib.util.spec_from_file_location("celtic_public_inputs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def burst_catalogue(sources):
    query = {
        "collection_concept_id": "C2709161906-ASF",
        "temporal": "2020-12-03T18:06:10Z,2020-12-03T18:06:55Z",
        "bounding_box": "-3.95,51.61,-3.93,51.62",
        "page_size": 15,
    }
    raw, receipt = sources.read(sources.CMR, 48_000, params=query)
    entries = json.loads(raw)["feed"]["entry"]
    vv, = [g for g in entries if g["id"] == BURST and g["title"] == BURST_TITLE]
    if vv["orbit_calculated_spatial_domains"] != [{"orbit_number": "35525"}]:
        raise ValueError("Unexpected burst orbit")
    footprint = []
    for polygon in vv["polygons"]:
        for segment in polygon:
            latlon = np.fromstring(segment, sep=" ").reshape(-1, 2)
            footprint.append(make_valid(Polygon(latlon[:, ::-1])))
    covered = [any(p.covers(Point(*xy)) for p in footprint) for xy in POINTS]
    return vv, {
        "receipt": receipt,
        "points_inside_vv_catalogue_polygon": covered,
        "catalogue_entries": [
            {key: g[key] for key in ("id", "title", "time_start", "time_end")} for g in entries
        ],
    }


def indexed_headers(sources, url, first_header):
    start, end = HEADER_INTERVAL
    cap = end - start + 1
    addr = f"{url}zarr.json?swansea_header_{start}_{end}=v1"
    headers = {"Accept-Encoding": "identity", "Range": f"bytes={start}-{end}"}
    with requests.get(addr, headers=headers, auth=lambda request: request,
                      timeout=(8, 15), stream=True) as response:
        interval = response.headers.get("Content-Range", "")
        if response.status_code != 206 or not interval.startswith(f"bytes {start}-{end}/"):
            raise ValueError("Unexpected public packet-header byte range")
        payload = response.raw.read(cap + 1, decode_content=False)
    if len(payload) != cap:
        raise ValueError("Incomplete packet-header byte range")
    text = payload.decode("utf-8")
    decoder = json.JSONDecoder()
    indexed = {}
    for match in re.finditer(r'{\s*"packet_version_number"', text):
        try:
            packet, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        indexed[packet["pri_count"] - first_header["pri_count"]] = packet
    selected = [indexed[row] for row in range(*ROWS)]
    for packet in selected:
        if any(packet[key] != first_header[key] for key in ROW_FIELDS):
            raise ValueError("Changing selected IW2 packet configuration")
        if packet["signal_type_name"] != "echo" or not packet["sync_marker_valid"] or packet["error_flag"]:
            raise ValueError("Invalid selected measurement packet")
    clocks = np.array([h["coarse_time"] - sources.GPS_AT_EPOCH + h["fine_time"] for h in selected])
    if np.any(np.diff(clocks) <= 0) or np.max(abs(np.diff(clocks) - first_header["pri"])) > 1 / 65_536:
        raise ValueError("Measured row clocks differ from selected PRI")
    receipt = {"url": addr, "bytes": len(payload), "http": 206, "content_range": interval,
               "sha256": sha256(payload).hexdigest()}
    return clocks, receipt


def read_echo(sources, root, h, w):
    row_chunk = ROWS[0] // h
    if (ROWS[1] - 1) // h != row_chunk:
        raise ValueError("Selected pulses must share one stored chunk row")

    def tile(column):
        data, receipt = sources.read(root + f"echo/c/{row_chunk}/{column}", 420_000, class_="echo")
        decoded = zstandard.ZstdDecompressor().decompress(data, max_output_size=h * w * 8)
        if len(decoded) != h * w * 8:
            raise ValueError("Unexpected echo storage dimensions")
        region = np.frombuffer(decoded, dtype="<c8").reshape(h, w)
        return region[ROWS[0] - h * row_chunk:ROWS[1] - h * row_chunk], receipt

    with ThreadPoolExecutor(max_workers=4) as executor:
        tiles = list(executor.map(tile, COLUMNS))
    iq = np.hstack([part for part, _ in tiles])
    if not np.all(np.isfinite(iq)) or not np.any(iq.real) or not np.any(iq.imag):
        raise ValueError("Invalid selected complex echo")
    return iq, [receipt for _, receipt in tiles]


def berth_diagnostics(sources, orbit, clocks, header, sample_columns, first_column):
    lo, la = np.deg2rad(POINTS).T
    ellipsoid_radius = 6_378_137
    e2 = 0.0066943799901413165
    prime_vertical = ellipsoid_radius / np.sqrt(1 - e2 * np.sin(la) ** 2)
    targets = np.stack((prime_vertical * np.cos(la) * np.cos(lo),
                        prime_vertical * np.cos(la) * np.sin(lo),
                        prime_vertical * (1 - e2) * np.sin(la)), axis=-1)
    origin = header["rank"] * header["pri"] + header["swst"]
    transmit = clocks - header["rank"] * header["pri"]
    send = orbit(transmit)
    output = []
    for target in targets:
        zero = brentq(lambda t: np.dot(orbit(t) - target, orbit(t, 1)), 15, 35)
        outbound = np.linalg.norm(send - target, axis=-1)
        travel = 2 * outbound / C
        for _ in range(4):
            inbound = np.linalg.norm(orbit(transmit + travel) - target, axis=-1)
            travel = (outbound + inbound) / C
        bins = (travel - origin) * FS
        output.append({
            "zero_doppler_utc_at_ellipsoid_height_zero": sources.iso(zero),
            "zero_doppler_inside_selected_receive_clock_span": bool(clocks[0] <= zero <= clocks[-1]),
            "two_way_effective_range_m": [float(travel.min() * C / 2), float(travel.max() * C / 2)],
            "uncalibrated_header_sample_index_bounds": [float(bins.min()), float(bins.max())],
            "all_64_header_only_sample_positions_inside_measured_tile": bool(
                np.min(bins) >= first_column + 1 and np.max(bins) <= first_column + sample_columns - 2
            ),
        })
    return output


def photo_metadata():
    query = {"action": "query", "prop": "imageinfo", "iiprop": "extmetadata", "titles": "|".join(WIKI_FILES),
             "format": "json", "iiextmetadatafilter": "DateTimeOriginal|LicenseShortName"}
    url = "https://commons.wikimedia.org/w/api.php"
    headers = {"Accept-Encoding": "identity", "User-Agent": "Civil Maritime Research Archive Check/1.0"}
    with requests.get(url, params=query, headers=headers, auth=lambda request: request,
                      timeout=(8, 12), stream=True) as response:
        if response.status_code != 200:
            return {"url": response.url, "http": response.status_code}
        raw = response.raw.read(30_001, decode_content=False)
        if len(raw) > 30_000:
            raise ValueError("Photo metadata exceeded the read cap")
        receipt = {"url": response.url, "http": response.status_code,
                   "bytes": len(raw), "sha256": sha256(raw).hexdigest()}
    pages = json.loads(raw)["query"]["pages"]
    return {
        "receipt": receipt,
        "entries": [
            {"title": page["title"], "date_taken": page["imageinfo"][0]["extmetadata"]["DateTimeOriginal"]["value"],
             "license": page["imageinfo"][0]["extmetadata"]["LicenseShortName"]["value"]}
            for page in pages.values() if "imageinfo" in page
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public_inputs", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--read-orbit", action="store_true", help="Repeat the optional 1.2 MB precise orbit replay")
    args = parser.parse_args()
    sources = load_sources(args.public_inputs)
    root = sources.BASE + f"burst_{GROUP}/"
    array_raw, array_receipt = sources.read(root + "echo/zarr.json", 4096)
    array = json.loads(array_raw)
    if array["shape"] != [1548, 24076] or array["data_type"] != "complex64":
        raise ValueError("Unexpected public IW2 array")
    h, w = array["chunk_grid"]["configuration"]["chunk_shape"]
    first_raw, first_receipt = sources.read(root + "zarr.json?swansea_prefix=3328", 3328, prefix=3328)
    first = sources.packets(first_raw, 1)[0]
    if (first["swath_number"], first["range_decimation"], first["samples_per_line"]) != (11, 11, 24076):
        raise ValueError("Unexpected first IW2 instrument packet")
    first_clock = first["coarse_time"] - sources.GPS_AT_EPOCH + first["fine_time"]
    with ThreadPoolExecutor(max_workers=5) as executor:
        nasa = executor.submit(burst_catalogue, sources)
        parent = executor.submit(sources.read, f"https://cmr.earthdata.nasa.gov/search/concepts/{PARENT}.json", 20_000)
        orbit = executor.submit(sources.orbit) if args.read_orbit else None
        headers = executor.submit(indexed_headers, sources, root, first)
        echo = executor.submit(read_echo, sources, root, h, w)
        focused, catalogue = nasa.result()
        _, parent_receipt = parent.result()
        orbit, orbit_receipt = orbit.result() if orbit else (None, None)
        clocks, interval_receipt = headers.result()
        iq, echo_receipts = echo.result()
    if abs(first_clock - sources.sec(focused["time_start"])) > 0.002:
        raise ValueError("First packet clock cannot be bound to official focused burst")
    iq = iq.astype(np.complex128)
    apodized = iq * np.hanning(len(iq))[:, None]
    rd = np.fft.fftshift(np.fft.fft(apodized, axis=0, norm="ortho"), axes=0)
    norm = float(np.sum(abs(apodized) ** 2))
    parseval_error = abs(norm - np.sum(abs(rd) ** 2)) / norm
    if not np.isfinite(rd).all() or parseval_error > 1e-11:
        raise ValueError("Selected public Doppler processing checks failed")
    diagnostics = berth_diagnostics(sources, orbit, clocks, first, iq.shape[1], COLUMNS[0] * w) if orbit else None
    result = {
        "parent": parent_receipt, "focused_geometry": catalogue,
        "first_packet": first_receipt, "echo_array": array_receipt, "precise_orbit": orbit_receipt,
        "selected_packet_headers": interval_receipt, "native_echo_chunks": echo_receipts,
        "first_packet_clock": sources.iso(first_clock),
        "first_packet_minus_catalogue_start_ms": (first_clock - sources.sec(focused["time_start"])) * 1000,
        "selected_receive_clock_span_utc": [sources.iso(t) for t in (clocks[0], clocks[-1])],
        "public_raw_array_shape": array["shape"], "raw_group": GROUP, "sample_spacing_m": C / (2 * FS),
        "doppler_bin_spacing_hz": 1 / (len(iq) * first["pri"]),
        "selected_rows_and_range_tiles": {"rows_stop_exclusive": ROWS, "range_tiles": COLUMNS},
        "iq_shape": list(iq.shape), "rd_shape": list(rd.shape), "rd_finite_nonzero_cells": int(np.count_nonzero(rd)),
        "range_compressed": False,
        "parseval_relative_error": float(parseval_error),
        "berth_geometry": diagnostics, "registers": REGISTERS, "photo_metadata": photo_metadata(),
    }
    args.receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

