"""Resolve two historical official daily point GeoParquet footers and projected read cost."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import io
import json
from pathlib import Path
import struct

import pyarrow.parquet as pq
import requests

HERE = Path(__file__).resolve().parent
BASE = "https://ocmgeodatastor1.blob.core.windows.net/marinecadastre/ais2024/"
POINT_COLUMNS = ("base_date_time", "mmsi", "geometry", "vessel_type", "sog")


def footer(session, url):
    with session.head(url, timeout=(6, 12), allow_redirects=False) as response:
        response.raise_for_status()
        size, etag = int(response.headers["Content-Length"]), response.headers["ETag"]

    def read(first, last):
        expected = f"bytes {first}-{last}/{size}"
        with session.get(url, headers={"Range":f"bytes={first}-{last}", "If-Match":etag,
                                      "Accept-Encoding":"identity"}, stream=True,
                         timeout=(8, 16), allow_redirects=False) as response:
            if (response.status_code != 206 or response.headers.get("Content-Range") != expected
                    or response.headers.get("ETag") != etag
                    or int(response.headers.get("Content-Length", 0)) != last - first + 1):
                raise ValueError("Unverified official GeoParquet byte range")
            length = last - first + 1
            body = bytearray()
            for part in response.iter_content(8192):
                body.extend(part)
                if len(body) > length:
                    raise ValueError("Unexpected excess GeoParquet footer bytes")
        if len(body) != length:
            raise ValueError("Truncated GeoParquet footer")
        return bytes(body)

    suffix = read(size - 8, size - 1)
    meta_bytes = struct.unpack("<I", suffix[:4])[0]
    if suffix[-4:] != b"PAR1" or not 0 < meta_bytes <= 2_097_152:
        raise ValueError("Invalid or oversized GeoParquet footer")
    raw = read(size - meta_bytes - 8, size - 9)
    return pq.read_metadata(io.BytesIO(b"PAR1" + raw + suffix)), size, etag, meta_bytes


def column_sizes(row_group):
    return {c.path_in_schema:c.total_compressed_size for c in
            (row_group.column(i) for i in range(row_group.num_columns))}


def inspect(item):
    day, scenes = item
    url = BASE + f"ais-{day}.parquet"
    retry = []
    for proxy in (False, True, False):
        try:
            with requests.Session() as session:
                session.trust_env = proxy
                metadata, size, etag, length = footer(session, url)
            break
        except requests.RequestException as exc:
            retry.append(type(exc).__name__)
    else:
        raise TimeoutError(f"GeoParquet footer transport failed for {day}: {retry}")
    geo = json.loads(metadata.metadata[b"geo"])
    column = metadata.schema.names.index("base_date_time")
    row_groups = [metadata.row_group(i) for i in range(metadata.num_row_groups)]
    sizes = [column_sizes(x) for x in row_groups]
    timing = [group.column(column).statistics for group in row_groups]
    cases = []
    for name, stamp in scenes.items():
        center = datetime.fromisoformat(stamp[:26])
        interval = center - timedelta(seconds=180), center + timedelta(seconds=180)
        groups = [i for i, stat in enumerate(timing) if stat is None or not stat.has_min_max
                  or (stat.min <= interval[1] and interval[0] <= stat.max)]
        costs = {key:sum(sizes[i][key] for i in groups) for key in POINT_COLUMNS}
        cases.append(dict(acquisition_utc_center=stamp, retained_row_groups=groups, projected_bytes=costs,
                          projected_total_bytes=sum(costs.values())))
    return dict(day=day, url=url, etag=etag, object_bytes=size, footer_bytes=length,
                footer_and_trailer_ranges_bytes=length+8, groups=metadata.num_row_groups,
                rows=metadata.num_rows, geo_version=geo["version"], geometry_encoding=geo["columns"]["geometry"]["encoding"],
                geometry_types=geo["columns"]["geometry"].get("geometry_types",[]),
                geometry_has_covering=bool(geo["columns"]["geometry"].get("covering")),
                row_group_spatial_pruning_verified=False, point_rows_read=0, transport_retries=retry,
                schema={v.name:str(v.type) for v in metadata.schema.to_arrow_schema()},
                cases=cases)


def run():
    fixed = (HERE.parent / "charleston_capella_august_admission" / "admission.json").read_bytes()
    groups = {}
    for v in json.loads(fixed)["case_results"]:
        stamp = v["pvp_utc"][1]
        groups.setdefault(stamp[:10], {})[v["stem"]] = stamp
    with ThreadPoolExecutor(2) as pool:
        result = list(pool.map(inspect, sorted(groups.items())))
    value = dict(daily_paths=result, point_rows_read=0, historic_noaa_filename_index=
                 "https://github.com/NOAA-OCM/ocm-marinecadastre-ais-vessel-traffic/blob/1259e868fa7d/data/daily-2024-parquet-filenames.md")
    return value


if __name__ == "__main__":
    result = run()
    with (HERE / "geoparquet_footer.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False), flush=True)
