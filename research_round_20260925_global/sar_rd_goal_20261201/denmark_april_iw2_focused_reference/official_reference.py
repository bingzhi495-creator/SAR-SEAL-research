"""Bounded official AIS audit on preregistered geometry, without detector inputs."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct
import sys
from unittest.mock import patch
import zlib

import numpy as np
from pyproj import Transformer
import requests
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union
from urllib3.exceptions import HTTPError


CMR_ID = "G2918401293-ASF"
CMR_URL = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
FIRST = datetime(2024, 4, 3, 5, 25, 5, 23582, tzinfo=timezone.utc)
LAST = datetime(2024, 4, 3, 5, 25, 5, 66994, tzinfo=timezone.utc)
T = (FIRST.timestamp() + LAST.timestamp()) / 2
OFFICIAL_ETAG = '"95863f59fc034c75194b5d12e348508e-66"'


def chunked_ranges(remote, member, receipt, *, scratch=None):
    header = remote.range(member.header_offset, member.header_offset + 30)
    if header[:4] != b"PK\x03\x04" or member.compress_type != 8:
        raise ValueError("The official CSV archive must have a DEFLATE member")
    name_length, extra_length = struct.unpack_from("<HH", header, 26)
    start = member.header_offset + 30 + name_length + extra_length
    size = 1 << 20
    end = min(start + member.compress_size, start + (128 << 20) - remote.received)
    receipt["remote_range_prefix_bytes"] = remote.received
    receipt["transport"] = "individually validated adjacent 1 MiB ranges"
    receipt["retryable_local_prefix"] = scratch is not None
    receipt["https_source_etag"] = OFFICIAL_ETAG
    receipt["range_network_received_bytes_this_run"] = 0
    decoder = zlib.decompressobj(-15)

    def fetch(first):
        last = min(first + size, end) - 1
        part = None if scratch is None else scratch / f"{OFFICIAL_ETAG.strip(chr(34))}-{first}-{last}.part"
        if part is not None and part.is_symlink():
            raise ValueError("AIS scratch part must be a regular file")
        with BytesIO() if part is None else part.open("a+b") as target:
            start_position = target.seek(0, 2)
            for attempt in range(5):
                received = target.tell()
                if received > last - first + 1:
                    raise ValueError("Oversized local AIS public range")
                if first + received > last:
                    break
                low = first + received
                range_header = f"bytes={low}-{last}"
                headers = {"Range": range_header, "If-Match": OFFICIAL_ETAG, "Accept-Encoding": "identity"}
                url = f"{remote.url}?reference_part={low}-{last}"
                try:
                    with requests.get(url, headers=headers, stream=True, timeout=(8, 20),
                                      allow_redirects=False) as response:
                        expected_range = f"bytes {low}-{last}/{remote.length}"
                        if response.status_code != 206 or response.headers.get("Content-Range") != expected_range:
                            raise ValueError(f"Unexpected public range response at {low}: {response.status_code}")
                        if (response.headers.get("Content-Encoding", "identity") != "identity"
                                or response.headers.get("ETag") != OFFICIAL_ETAG):
                            raise ValueError("Expected the exact original official compressed archive")
                        for block in response.iter_content(16 << 10):
                            if target.tell() + len(block) > last - first + 1:
                                raise ValueError("Public response overran its validated range")
                            target.write(block)
                        if target.tell() != last - first + 1:
                            raise OSError("Short official range")
                        break
                except (requests.RequestException, HTTPError, OSError):
                    target.flush()
                    if attempt == 4:
                        raise
            transferred = target.tell() - start_position
            target.seek(0)
            return target.read(), transferred

    starts = range(start, end, size)
    workers = 10
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for step in range(0, len(starts), workers):
            bodies, transferred = zip(*pool.map(fetch, starts[step:step + workers]))
            receipt.setdefault("remote_completed_ranges", 0)
            receipt["remote_completed_ranges"] += len(bodies)
            receipt["remote_range_prefix_bytes"] += sum(map(len, bodies))
            receipt["range_network_received_bytes_this_run"] += sum(transferred)
            for body in bodies:
                yield decoder.decompress(body)
            print(f"Read {receipt['remote_range_prefix_bytes'] // size} MiB of the public AIS prefix", flush=True)


def read_nominal():
    response = requests.get(CMR_URL, params={"concept_id": CMR_ID}, timeout=(8, 20),
                            allow_redirects=False)
    response.raise_for_status()
    item, = response.json()["items"]
    if response.status_code != 200 or item["meta"]["concept-id"] != CMR_ID:
        raise ValueError("Exact public burst not identified")
    group = item["umm"]["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]
    polygon, = group["GPolygons"]
    points = polygon["Boundary"]["Points"]
    return Polygon([(p["Longitude"], p["Latitude"]) for p in points])


def support(grid_path):
    raw = grid_path.read_bytes()
    fields = json.loads(raw)
    centers = np.asarray(fields["centers_6933"], dtype=float)
    if centers.shape != (18, 2) or fields["epsg"] != 6933 or fields["cell_size_m"] != 500:
        raise ValueError("Unexpected common-support cell geometry")
    ordered = centers[np.lexsort((centers[:, 1], centers[:, 0]))]
    complete = unary_union([box(e - 250, n - 250, e + 250, n + 250) for e, n in ordered])
    selected = unary_union([box(e - 205, n - 205, e + 205, n + 205)
                            for e, n in ordered[np.rint(np.linspace(0, 17, 4)).astype(int)]])
    if complete.area != 4_500_000 or selected.area != 672_400:
        raise ValueError("Invalid geometry overlap for this assay")
    return complete, selected, sha256(raw).hexdigest()


def read_tracks(project, nominal, scratch, official_cache, *, burst=33, center=T):
    sys.path.insert(0, str(project / "denmark_measured_center_ais"))
    import align_ais
    if official_cache is None:
        if scratch is not None:
            scratch.mkdir(parents=True, exist_ok=True)
        source = partial(chunked_ranges, scratch=scratch)
    else:
        if (official_cache.name != "aisdk-2024-04-03.zip" or official_cache.is_symlink()
                or not official_cache.is_file() or official_cache.stat().st_size != 549963316):
            raise ValueError("Expected the standalone official Danish ZIP for April 3")

        def source(remote, member, receipt):
            receipt["transport"] = "standalone public ZIP cache verified against the remote central directory"
            receipt["used_matching_local_zip"] = True
            yield from align_ais.local_chunks(official_cache, member, remote.length)

    with patch.object(align_ais, "remote_chunks", source):
        tracks, receipt = align_ais.census("20240403", {burst: center}, nominal.bounds, None)
    if receipt["crc32_of_public_csv"] != "2f8e59cc":
        raise ValueError("Unexpected official CSV central-directory CRC")
    return tracks, receipt, align_ais.track_position


def run(project, grid_path, output, scratch, official_cache):
    nominal = read_nominal()
    cells, panels, grid_hash = support(grid_path)
    tracks, receipt, track_position = read_tracks(project, nominal, scratch, official_cache)
    project_footprint = Transformer.from_crs(4326, 6933, always_xy=True)
    local = Transformer.from_crs(6933, 32633, always_xy=True)
    from shapely.ops import transform
    neighborhood = transform(local.transform, cells).buffer(200)

    counts = {}
    for width in (30, 60):
        timing = Counter()
        count = dict(nominal_burst=0, beam_support_cells=0, near_support_200m=0, focused_panels=0)
        for track in tracks.values():
            position, status = track_position(track, T, width)
            timing[status] += 1
            if position is None:
                continue
            projected = project_footprint.transform(*position)
            count["nominal_burst"] += nominal.covers(Point(position))
            count["beam_support_cells"] += cells.covers(Point(projected))
            count["near_support_200m"] += neighborhood.covers(Point(local.transform(*projected)))
            count["focused_panels"] += panels.covers(Point(projected))
        counts[width] = dict(counts=count, bracket_status=dict(timing))

    result = dict(cmr_burst=CMR_ID, rd_aperture_centroid_utc=datetime.fromtimestamp(T, timezone.utc).isoformat(),
                  support_geometry_sha256=grid_hash, conditions=counts, archive=receipt,
                  reference_identity_rows_saved=False, formal_confirmation_scored=False)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("input_grid", type=Path)
    parser.add_argument("output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--scratch", type=Path, help="Optional temporary prefix storage for resumable transfers")
    modes.add_argument("--official-cache", type=Path, help="Previously downloaded standalone Danish public ZIP")
    args = parser.parse_args()
    run(args.project, args.input_grid, args.output, args.scratch, args.official_cache)
