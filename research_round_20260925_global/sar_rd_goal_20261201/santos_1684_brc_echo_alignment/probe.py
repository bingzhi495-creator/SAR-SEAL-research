"""Verify Santos archived waveform ordering and nominal focused-burst coverage."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import groupby
import json
from pathlib import Path
import re
from urllib.parse import urlsplit
import zlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from shapely.geometry import Point, Polygon


AUTHOR_COMMIT = "f0244e9440b68598e7828163bc2744f8f0e27273"
README_COMMIT = "6a539ba59b2a4820e30e12b792893b63098cd190"
GITHUB_API = "https://api.github.com/repos/jmfriedt/sentinel1_level0/"
AUTHOR_RAW = "https://raw.githubusercontent.com/jmfriedt/sentinel1_level0/"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
PORT = ("https://huggingface.co/datasets/vinicius-souza/antaq/resolve/"
        "main/silver/Atracacao/ano=2021/data.parquet")
RAW = "S1B_IW_RAW__0SDV_20210216T083028_20210216T083100_025629_030DEF_1684"
SLC = "S1B_IW_SLC__1SDV_20210216T083030_20210216T083058_025629_030DEF_68C4"
PREFIX = 2_097_152


def read(url, cap, *, params=None, prefix=None, mirror_redirect=False):
    headers = {"Accept-Encoding": "identity"}
    if prefix:
        headers["Range"] = f"bytes=0-{prefix - 1}"
    with requests.Session() as session:
        session.auth = lambda request: request
        for _ in range(2):
            with session.get(url, params=params, headers=headers, stream=True, allow_redirects=False,
                             timeout=(7, 18)) as response:
                if response.is_redirect and mirror_redirect:
                    target = urlsplit(response.headers["Location"])
                    assert target.scheme == "https" and target.hostname.endswith((".hf.co", ".huggingface.co"))
                    url = target.geturl()
                    continue
                body = response.raw.read(cap + 1, decode_content=True)
                if not response.ok or len(body) > cap:
                    raise RuntimeError(f"Expected bounded successful public read from {urlsplit(url).hostname}")
                return body, {
                    "source": "public-domain CDN for dataset mirror" if mirror_redirect else response.url,
                    "status": response.status_code, "bytes": len(body), "sha256": sha256(body).hexdigest(),
                    "content_range": response.headers.get("Content-Range"),
                }
    raise RuntimeError("No bounded body from the ordinary public CDN")


def code_levels(source):
    arrays = {key.decode(): np.fromstring(values.replace(b",", b" "), dtype=np.float32, sep=" ")
              for key, values in re.findall(rb"float (BRC\d|NRL\d|SF)\[\d+\]\s*=\s*\{(.*?)\}", source, re.S)}
    levels = []
    for k, max_code in enumerate((3, 4, 6, 9, 15)):
        simple = arrays[f"BRC{k}"]
        normal = arrays[f"NRL{k}"]
        # Ignore sign. Within each block, all I/Q magnitudes share the same table and scale.
        possible_levels = [np.r_[np.arange(max_code), saturated_level] for saturated_level in simple]
        possible_levels.extend(normal * scale for scale in arrays["SF"][len(simple):])
        levels.append(np.asarray(possible_levels, dtype=np.float64))
    return levels


def reconstruct_modes(body, levels):
    decoded = zlib.decompressobj(31).decompress(body, 34_000_000)
    lines = decoded.split(b"\n")
    assert all(text in lines for text in (b"# name: x7", b"# rows: 1547", b"# columns: 23990"))
    translate = bytes.maketrans(b"(,)", b"   ")
    selected = [line for line in lines[:-1] if line.strip() and not line.startswith(b"#")]
    masks = np.zeros((len(selected), 94), dtype=np.uint8)
    for r, text in enumerate(selected):
        row = np.abs(np.fromstring(text.translate(translate), dtype=np.float64, sep=" "))
        assert row.size == 47_980 and np.isfinite(row).all()
        for b in range(94):
            magnitudes = np.unique(row[512 * b:512 * (b + 1)])
            for mode, levels_for_mode in enumerate(levels):
                if len(magnitudes) > levels_for_mode.shape[1]:
                    continue
                distances = np.abs(levels_for_mode[:, :, None] - magnitudes[None, None, :]).min(axis=1)
                if np.all(distances <= 1.2e-5, axis=1).any():
                    masks[r, b] |= 1 << mode
    return masks


def waveform_archive():
    root = AUTHOR_RAW + AUTHOR_COMMIT + "/"
    files = {
        "reconstruct.c": 12_000, "read_file.c": 12_000, "packet_decode.c": 12_000,
        "saopaolo/brc.dat.gz": 290_000, "saopaolo/result_length.index.gz": 41_000,
        "saopaolo/result_length.dat.gz": 2_000, "saopaolo/pulse_compression.m": 6_000,
        "saopaolo/go.m": 6_000,
        **{f"saopaolo/brc{k}.dat.gz": 30_000 for k in range(1, 9)},
    }
    with ThreadPoolExecutor(max_workers=7) as pool:
        pending = {name: pool.submit(read, root + name, cap) for name, cap in files.items()}
        pending["saopaolo/result7.dat.gz"] = pool.submit(read, root + "saopaolo/result7.dat.gz", PREFIX, prefix=PREFIX)
        pending["authored_commit"] = pool.submit(read, GITHUB_API + "commits/" + AUTHOR_COMMIT, 70_000)
        pending["README.md"] = pool.submit(read, AUTHOR_RAW + README_COMMIT + "/README.md", 30_000)
        records = {key: future.result() for key, future in pending.items()}
    bodies = {key: value[0] for key, value in records.items()}
    receipts = {key: value[1] for key, value in records.items()}
    assert receipts["saopaolo/result7.dat.gz"]["content_range"] == "bytes 0-2097151/44654686"
    commit = json.loads(bodies["authored_commit"])
    published = {f["filename"] for f in commit["files"] if f["status"] == "added"}
    assert commit["sha"] == AUTHOR_COMMIT and set(files) - published == {"reconstruct.c", "read_file.c", "packet_decode.c"}
    assert RAW.encode() in bodies["README.md"] and SLC.encode() in bodies["README.md"]
    assert b"load(\"result7.dat\");x1=x7" in bodies["saopaolo/pulse_compression.m"]
    length = [int(line) for line in gzip.decompress(bodies["saopaolo/result_length.dat.gz"]).splitlines()]
    indices = [int(line) for line in gzip.decompress(bodies["saopaolo/result_length.index.gz"]).splitlines()]
    grouped = [list(group) for _, group in groupby(enumerate(indices), key=lambda row: row[1] - row[0])]
    runs = [(group[0][1], group[-1][1], len(group)) for group in grouped]
    brc = [tuple(map(int, line.split())) for line in gzip.decompress(bodies["saopaolo/brc.dat.gz"]).splitlines()]
    assert len(brc) == len(length) and len(runs) == 9 and all(count == 1548 for _, _, count in runs)
    assert all(length[one_based - 1] == 23_990 for one_based in indices)
    assert all(len(row) == (samples + 255) // 256 for row, samples in zip(brc, length))
    modes = reconstruct_modes(bodies["saopaolo/result7.dat.gz"], code_levels(bodies["reconstruct.c"]))
    assert len(modes) == 65 and np.isin(modes, [1, 2, 4, 8, 16]).all()
    candidates = []
    for group_index, (start, _, _) in enumerate(runs, 1):
        for offset in (0, 1):
            first = start - 1 + offset
            blocks = np.asarray(brc[first:first + len(modes)], dtype=np.uint8)
            assert blocks.shape == modes.shape
            mismatches = int(np.count_nonzero((modes & (1 << blocks)) == 0))
            candidates.append({"group_one_based": group_index, "zero_based_offset_at_group_start": offset,
                               "first_one_based_echo_row": first + 1, "mismatched_blocks": mismatches})
    candidates.sort(key=lambda case: case["mismatched_blocks"])
    siblings = {}
    for k in range(1, 9):
        member = [tuple(map(int, line.split())) for line in gzip.decompress(bodies[f"saopaolo/brc{k}.dat.gz"]).splitlines()]
        siblings[str(k)] = [{"group_one_based": group, "zero_based_offset_at_group_start": offset}
                            for group, (start, _, _) in enumerate(runs, 1) for offset in (0, 1)
                            if brc[start - 1 + offset:start - 1 + offset + len(member)] == member]
    assert candidates[0]["mismatched_blocks"] == 0 and candidates[1]["mismatched_blocks"] > 0
    return {
        "publication_commit": AUTHOR_COMMIT, "publication_date": commit["commit"]["author"]["date"],
        "publication_message": commit["commit"]["message"], "public_response_receipts": receipts,
        "authored_IW2_echo_index_runs_one_based_closed": runs, "echo_lengths_and_counts": sorted(Counter(length).items()),
        "BRC_mode_counts_0_through_4": [int(np.count_nonzero(modes == 1 << i)) for i in range(5)],
        "BRC_mode_tolerance_amplitude_units": 1.2e-5, "complete_IQ_rows_compared": len(modes),
        "compared_BRC_blocks_per_candidate": modes.size, "BRC_member_exact_match_controls": siblings,
        "waveform_IQ_mode_binding_and_controls": candidates,
        "no_absolute_echo_clock_field_observed": True,
    }


def utc(text):
    return datetime.fromisoformat(text.removesuffix("Z")).replace(tzinfo=timezone.utc)


def facility_positions():
    body, receipt = read(PORT, 3_100_000, mirror_redirect=True)
    assert receipt["sha256"] == "ee34a78e0d4448e46e2b554b3fcae7e7e10f9ea7d3f1b9e60a75235a33feae71"
    columns = ["IDAtracacao", "Complexo Portuário", "Coordenadas", "Data Atracação", "Data Desatracação"]
    table = pq.ParquetFile(BytesIO(body)).read(columns=columns).to_pandas()
    santos = table[table["Complexo Portuário"].fillna("").str.contains("Santos", case=False, regex=False)]
    arrival = pd.to_datetime(santos["Data Atracação"], dayfirst=True, errors="coerce")
    departure = pd.to_datetime(santos["Data Desatracação"], dayfirst=True, errors="coerce")
    start, end = utc("2021-02-16T08:30:28Z"), utc("2021-02-16T08:31:00Z")
    window_ids = []
    for offset in (0, -3):
        clock = timezone(timedelta(hours=offset))
        low, high = (t.astimezone(clock).replace(tzinfo=None) for t in (start, end))
        window_ids.append(set(santos.loc[(arrival <= low) & (departure >= high), "IDAtracacao"].dropna()))
    common = santos[santos["IDAtracacao"].isin(set.intersection(*window_ids))]
    facility_coordinates = {tuple(map(float, text.split(","))) for text in common["Coordenadas"].dropna()
                            if re.fullmatch(r"-\d+\.\d+,-\d+\.\d+", text)}
    return len(common), facility_coordinates, {**receipt, "source": PORT}


def official_bursts():
    params = {"collection_concept_id": "C2709161906-ASF", "temporal": "2021-02-16T08:30:25Z,2021-02-16T08:31:05Z",
              "page_size": 120, "bounding_box": "-47.7,-25.7,-44.5,-23.2"}
    with ThreadPoolExecutor(max_workers=2) as pool:
        result = pool.submit(facility_positions)
        body, cmr_receipt = read(CMR, 520_000, params=params)
        count, facilities, port_receipt = result.result()
    source = json.loads(body)
    assert source["hits"] == len(source["items"]), "the one-page public response must contain all matches"
    rows = []
    for entry in source["items"]:
        u = entry["umm"]
        granule = u["GranuleUR"]
        if "_IW2_" not in granule or "_VV_" not in granule:
            continue
        fields = {a["Name"]: a["Values"][0] for a in u["AdditionalAttributes"]}
        polygon, = u["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
        boundary = Polygon([(p["Longitude"], p["Latitude"]) for p in polygon["Boundary"]["Points"]]).buffer(0)
        temporal = u["TemporalExtent"]["RangeDateTime"]
        rows.append({"concept_id": entry["meta"]["concept-id"], "granule": granule,
                     "zero_doppler_first_line": fields["AZIMUTH_TIME"], "catalogue_window": temporal,
                     "is_68C4": granule.endswith("_68C4-BURST"), "SLC_burst_index": int(fields["BURST_INDEX"]),
                     "focused_shape": [int(fields[key]) for key in ("LINES_PER_BURST", "SAMPLES_PER_BURST")],
                     "nominal_polygon_facility_point_count": sum(boundary.covers(Point(*point)) for point in facilities)})
    rows.sort(key=lambda row: row["zero_doppler_first_line"])
    return {"metadata_receipt": cmr_receipt, "bounded_metadata_all_results_count": source["hits"],
            "whole_product_clock_invariant_port_records": count, "distinct_facility_point_count": len(facilities),
            "port_record_receipt": port_receipt, "official_IW2_VV_bursts": rows,
            "native_echo_per_burst_timestamp_registration": "not established",
            "facility_geometry_type": "published port facility points, not per-berth or per-vessel locations"}


def run():
    with ThreadPoolExecutor(max_workers=2) as pool:
        waveform = pool.submit(waveform_archive)
        geometry = pool.submit(official_bursts)
        return {"author_attributed_L0_product": RAW, "official_matching_L1_product": SLC,
                "within_archive_alignment": waveform.result(), "official_burst_coverage": geometry.result(),
                "target_truth_and_score_status": "not established and not scored"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    args.receipt.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf-8")
