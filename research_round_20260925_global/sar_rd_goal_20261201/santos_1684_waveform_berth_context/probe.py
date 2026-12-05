"""Read a Santos complex waveform prefix and independently count port occupancy."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.parse import urlsplit
import zlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from scipy.signal import fftconvolve
from shapely.geometry import Point, Polygon


RAW = "S1B_IW_RAW__0SDV_20210216T083028_20210216T083100_025629_030DEF_1684"
SOURCE = "https://raw.githubusercontent.com/jmfriedt/sentinel1_level0/main/"
CARGO = ("https://huggingface.co/datasets/vinicius-souza/antaq/resolve/"
         "main/silver/Atracacao/ano=2021/data.parquet")
EXPECTED_TABLE = "ee34a78e0d4448e46e2b554b3fcae7e7e10f9ea7d3f1b9e60a75235a33feae71"
PREFIX = 2_097_152


def read(url, cap, *, params=None, span=None, public_cdn=False):
    headers = {"Accept-Encoding": "identity"}
    if span is not None:
        headers["Range"] = f"bytes=0-{span - 1}"
    with requests.Session() as session:
        session.auth = lambda request: request
        session.rebuild_auth = lambda request, response: request.headers.pop("Authorization", None)
        for _ in range(2):
            with session.get(url, params=params, headers=headers, stream=True,
                             allow_redirects=False, timeout=(6, 13)) as response:
                if public_cdn and response.is_redirect:
                    target = urlsplit(response.headers["Location"])
                    assert target.scheme == "https" and (
                        target.hostname.endswith(".hf.co") or target.hostname.endswith(".huggingface.co")
                    )
                    url = target.geturl()
                    continue
                body = response.raw.read(cap + 1, decode_content=True)
                if not response.ok or len(body) > cap:
                    raise RuntimeError(f"Expected bounded public response for {urlsplit(url).hostname}")
                return body, {
                    "host": urlsplit(response.url).hostname, "status": response.status_code,
                    "bytes": len(body), "sha256": sha256(body).hexdigest(),
                    "content_range": response.headers.get("Content-Range"),
                }
    raise RuntimeError("No public dataset body after the ordinary CDN redirect")


def waveform():
    body, receipt = read(SOURCE + "saopaolo/result7.dat.gz", PREFIX, span=PREFIX)
    assert receipt["content_range"] == f"bytes 0-{PREFIX - 1}/44654686"
    plain = zlib.decompressobj(31).decompress(body, 34_000_000)
    rows = plain.split(b"\n")
    assert b"# type: complex matrix" in rows and b"# rows: 1547" in rows and b"# columns: 23990" in rows
    values = []
    lf = bytes.maketrans(b"(,)", b"   ")
    for line in rows[:-1]:
        if line.startswith(b"#") or not line.strip():
            continue
        interleaved = np.fromstring(line.translate(lf), dtype=np.float64, sep=" ")
        if interleaved.size != 2 * 23_990 or not np.isfinite(interleaved).all():
            raise RuntimeError("Published complete Octave matrix row has unexpected data")
        values.append(interleaved[0::2] + 1j * interleaved[1::2])
        if len(values) == 48:
            break
    if len(values) != 48:
        raise RuntimeError(f"Only {len(values)} complete complex lines within the bounded waveform prefix")
    fs = (4 / 11) * 4 * 37.53472224e6
    rate = 1160 * 37.53472224e6 ** 2 / 2 ** 21
    t = np.arange(round(2327 * fs / 37.53472224e6)) / fs
    initial = rate / (4 * 37.53472224e6) - 10546 * 37.53472224e6 / 2 ** 14
    chirp = np.exp(2j * np.pi * (initial * t + rate * t ** 2 / 2)) / np.sqrt(len(t))
    iq = np.stack(values)[:, :len(chirp) + 511]
    compressed = fftconvolve(iq, np.conj(chirp[::-1])[None, :], mode="valid", axes=1)
    rd = np.fft.fftshift(np.fft.fft(compressed * np.hanning(48)[:, None], axis=0, norm="ortho"), axes=0)
    src, program = read(SOURCE + "saopaolo/pulse_compression.m", 6000)
    assert b"result7.dat" in src and b"xcorr(x1(k,:),nomchip)" in src and b"if (1==0)" in src
    return {
        "archive_url": SOURCE + "saopaolo/result7.dat.gz", "archive_prefix": receipt,
        "original_archive_matrix_shape_declaration": [1547, 23990],
        "complete_finite_complex_source_lines_parsed": len(values),
        "author_program_url": SOURCE + "saopaolo/pulse_compression.m", "author_program_receipt": program,
        "author_example_processing_block_disabled_by_default": True,
        "our_range_doppler_matrix_shape": list(rd.shape),
        "finite_nonzero_coefficients": int(np.count_nonzero(np.isfinite(rd) & (abs(rd) > 0))),
        "actual_independent_packet_or_UTC_binding": False,
    }


def source_footprint():
    cmr = "https://cmr.earthdata.nasa.gov/search/granules.json"
    body, receipt = read(cmr, 25000, params={"provider": "ASF", "producer_granule_id": RAW})
    entry, = [item for item in json.loads(body)["feed"]["entry"] if item["title"] == RAW + "-RAW"]
    assert entry["id"] == "G2011221315-ASF"
    coords = [float(field) for field in entry["polygons"][0][0].split()]
    return Polygon(zip(coords[1::2], coords[::2])).buffer(0), entry["time_start"], entry["time_end"], receipt


def berth_counts(geo, start, stop):
    payload, receipt = read(CARGO, 3_100_000, public_cdn=True)
    assert receipt["sha256"] == EXPECTED_TABLE
    columns = ["IDAtracacao", "IDBerco", "Complexo Portuário", "Coordenadas", "Data Atracação",
               "Data Desatracação", "Tipo de Navegação da Atracação", "Nº do IMO"]
    file = pq.ParquetFile(BytesIO(payload))
    table = file.read(columns=columns).to_pandas()
    santos = table[table["Complexo Portuário"].fillna("").str.contains("Santos", case=False, regex=False)].copy()
    arrives = pd.to_datetime(santos["Data Atracação"], dayfirst=True, errors="coerce")
    departs = pd.to_datetime(santos["Data Desatracação"], dayfirst=True, errors="coerce")
    start = datetime.fromisoformat(start.replace("Z", "+00:00"))
    stop = datetime.fromisoformat(stop.replace("Z", "+00:00"))
    surveys, matched = {}, []
    for offset in (0, -3):
        zone = timezone(timedelta(hours=offset))
        low, high = (when.astimezone(zone).replace(tzinfo=None) for when in (start, stop))
        subset = santos[(arrives <= low) & (departs >= high)]
        matched.append(set(subset["IDAtracacao"].dropna()))
        surveys[str(offset)] = {"full_interval_rows": len(subset), "distinct_IMO_count": int(subset["Nº do IMO"].nunique())}
    keep = santos[santos["IDAtracacao"].isin(set.intersection(*matched))]
    facility_pairs = {
        tuple(float(value) for value in text.split(","))
        for text in keep["Coordenadas"].dropna() if re.fullmatch(r"-\d+\.\d+,-\d+\.\d+", text)
    }
    return {
        "public_antaq_derived_copy": CARGO, "parquet_receipt": receipt, "file_rows": file.metadata.num_rows,
        "published_santos_facility_rows": len(santos),
        "santos_rows_with_valid_actual_mooring_dates": int((arrives.notna() & departs.notna() & (arrives <= departs)).sum()),
        "clock_hypotheses": surveys, "clock_invariant_full_window_rows": len(keep),
        "clock_invariant_distinct_imo_numbers_count": int(keep["Nº do IMO"].nunique()),
        "clock_invariant_distinct_berth_codes_count": int(keep["IDBerco"].nunique()),
        "clock_invariant_distinct_reported_facility_positions": len(facility_pairs),
        "reported_coordinate_order": "longitude,latitude, consistent with Santos harbour geography",
        "clock_invariant_facility_positions_inside_nominal_raw_footprint": sum(
            geo.covers(Point(lon, lat)) for lon, lat in facility_pairs
        ),
    }


def run():
    with ThreadPoolExecutor(max_workers=2) as pool:
        signal = pool.submit(waveform)
        geo, start, stop, receipt = source_footprint()
        archive = berth_counts(geo, start, stop)
        return {"RAW_parent": RAW, "official_acquisition_utc": [start, stop], "official_cmr_receipt": receipt,
                "author_attributed_complex_samples": signal.result(), "separate_port_record_context": archive,
                "synchronously_grounded_individual_echo": False, "score_status": "not_run"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    output = parser.parse_args().receipt
    output.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf-8")
