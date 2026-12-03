"""Official RFInject 2024 coverage intersection and bounded Dakota reference probe."""
import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta
from hashlib import sha256
import io
import json
from pathlib import Path

import requests
from shapely.geometry import Point, box, shape
from shapely.ops import unary_union
import zstandard

from savannah_projected import CASES, CMR

CATALOG = "https://huggingface.co/datasets/RFInject/v1/resolve/main/RFInject.csv"
ZARR = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
DEC = "S1A_IW_RAW__0SDV_20241207T004040_20241207T004113_056879_06FC24_42EC"
DOC = "s1a-iw-raw-s-vv-20241207t004040-20241207t004113-056879-06fc24.zarr/burst_0/echo/zarr.json"
NHD = "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/10/query"
AIS = "https://noaaocm.blob.core.windows.net/ais/csv2/csv2024/ais-2024-12-07.csv.zst"
S3 = "https://asf-ngap2w-p-s1-raw-98779950.s3.us-west-2.amazonaws.com/"
CAP = 2 * 1024**2
BLOCK = 512 * 1024


def bounded(url, limit, params=None):
    with requests.get(url, params=params, stream=True, timeout=(5, 12)) as response:
        response.raise_for_status()
        result = response.raw.read(limit + 1, decode_content=True)
        assert len(result) <= limit
        return result, response.headers.get("ETag")


def archive_screen():
    content, _ = bounded(CATALOG, 650_000)
    products = {row["Name"].removesuffix(".SAFE"): row for row in csv.DictReader(io.StringIO(content.decode("utf-8-sig")))}
    island_bounds = [(-178, 27, -177, 29), (-162, 4, -161, 7), (-177, .2, -176, 1.2),
                  (-161, -.5, -159, 1), (-171, -.8, -169, -.1), (165.5, 18.5, 167, 20), (-163, 15.8, -161, 17.7)]
    regions = dict(contiguous=box(-125.5, 24, -65, 49.5), alaska_east=box(-180, 50, -129, 72),
                   alaska_west=box(171, 50, 180, 55.5), hawaii=box(-179, 17, -154, 30),
                   puerto_rico_usvi=box(-68, 17, -64, 19.5), guam_cnmi=box(144, 12, 147, 21),
                   american_samoa=box(-172, -15.5, -168, -10), outlying_islands=unary_union([box(*b) for b in island_bounds]))
    coordinates = {key: shape(ast.literal_eval(row["GeoFootprint"])) for key, row in products.items() if "_2024" in key}
    assert all(g.is_valid for g in coordinates.values())
    checks = {label: sorted(key for key, g in coordinates.items() if g.intersects(region)) for label, region in regions.items()}
    return coordinates[DEC], dict(source=CATALOG, bytes=len(content), sha256=sha256(content).hexdigest(),
                              unique_total=len(products), unique_2024=len(coordinates), nominal_screen_hits=checks,
                              regional_screen_bounds={k: g.bounds for k, g in regions.items()}, outlying_island_subchecks=island_bounds,
                              savannah_20241003_present={k: stem in products for k, stem in CASES.items()})


def rf_and_lake(aoi):
    data, etag = bounded(ZARR + DOC, 4096)
    meta = json.loads(data)
    nhd, _ = bounded(NHD, 100_000, dict(f="geojson", where="GNIS_Name='Lake Darling'",
                      geometryType="esriGeometryEnvelope", geometry=",".join(map(str, aoi.bounds)),
                      inSR=4326, outSR=4326, spatialRel="esriSpatialRelIntersects", returnGeometry="true",
                      outFields="GNIS_Name,FCode", geometryPrecision=6, maxAllowableOffset=.00003))
    nhd_doc = json.loads(nhd)
    assert nhd_doc.get("type") == "FeatureCollection" and not nhd_doc.get("exceededTransferLimit")
    lake = unary_union([shape(feature["geometry"]) for feature in nhd_doc["features"]]).intersection(aoi)
    assert not lake.is_empty and lake.is_valid
    return lake, dict(asset=ZARR + DOC, asset_bytes=len(data), asset_etag=etag, asset_sha256=sha256(data).hexdigest(),
                      echo_shape=meta["shape"], echo_dtype=meta["data_type"],
                      lake_source=NHD, lake_response_sha256=sha256(nhd).hexdigest(), lake_bytes=len(nhd),
                      lake_features=len(nhd_doc["features"]), footprint_intersects_lake=True,
                      outline_degrees_squared=lake.area, echo_payload_bytes=0)


def port_admission():
    params = dict(collection_concept_id="C1214470561-ASF", page_size=30,
                  temporal="2024-10-04T00:00:00Z,2024-10-05T00:00:00Z", bounding_box="-81.18,31.88,-79.85,32.91")
    response, _ = bounded(CMR, 80_000, params)
    ids = [row["producer_granule_id"] for row in json.loads(response)["feed"]["entry"]]
    direct = {}
    for key, stem in CASES.items():
        with requests.get(S3 + stem + ".zip", headers={"Range": "bytes=0-7", "Accept-Encoding": "identity"},
                          stream=True, allow_redirects=False, timeout=(5, 8)) as r:
            direct[key] = dict(status=r.status_code, content_range=r.headers.get("Content-Range"), source=S3 + stem + ".zip")
    return dict(same_port_date_query=params, cmr_results=ids, direct_asf_s3=direct)


def prefix_admission(aoi, lake):
    start = datetime.fromisoformat("2024-12-07T00:40:40.669")
    end = datetime.fromisoformat("2024-12-07T00:41:13.068")
    mid = start + (end - start) / 2
    intervals = {str(t): (mid - timedelta(seconds=t), mid + timedelta(seconds=t)) for t in (30, 60, 180)}
    intervals["during_nominal"] = (start, end)
    point_counts = {k: dict(nationwide=0, invalid=0, nominal=0, lake=0) for k in intervals}
    accepted = 0
    row_count = 0
    tag = None
    expected_size = None
    header = None
    pending = b""
    digest = sha256()
    codec = zstandard.ZstdDecompressor().decompressobj()
    min_time, max_time, previous, decreases = None, None, None, 0
    x0, y0, x1, y1 = aoi.bounds
    with requests.Session() as client:
        client.trust_env = False
        for offset in range(0, CAP, BLOCK):
            headers = {"Range": f"bytes={offset}-{offset+BLOCK-1}", "Accept-Encoding": "identity"}
            if tag:
                headers["If-Match"] = tag
            with client.get(AIS, headers=headers, stream=True, allow_redirects=False, timeout=(5, 10)) as response:
                size = int(response.headers.get("Content-Range", "/0").rsplit("/", 1)[-1])
                current_tag = response.headers.get("ETag")
                assert (response.status_code == 206 and current_tag and (tag is None or tag == current_tag)
                        and (expected_size is None or expected_size == size)
                        and response.headers.get("Content-Range") == f"bytes {offset}-{offset+BLOCK-1}/{size}"
                        and int(response.headers.get("Content-Length", 0)) == BLOCK
                        and response.headers.get("Content-Encoding", "identity") == "identity")
                data = response.raw.read(BLOCK + 1)
                assert len(data) == BLOCK
            tag, expected_size = current_tag, size
            accepted += len(data)
            digest.update(data)
            full = pending + codec.decompress(data)
            if b"\n" not in full:
                pending = full
                continue
            complete, pending = full.rsplit(b"\n", 1)
            rows = csv.reader(io.StringIO(complete.decode("utf-8-sig")))
            if header is None:
                header = {word.casefold(): i for i, word in enumerate(next(rows))}
                x = header.get("longitude", header.get("lon"))
                y = header.get("latitude", header.get("lat"))
                timed = header["base_date_time"] if "base_date_time" in header else header["basedatetime"]
                assert x is not None and y is not None
            for row in rows:
                row_count += 1
                timestamp = datetime.fromisoformat(row[timed].removesuffix("Z"))
                min_time = min(min_time, timestamp) if min_time else timestamp
                max_time = max(max_time, timestamp) if max_time else timestamp
                decreases += int(previous is not None and timestamp < previous)
                previous = timestamp
                keys = [k for k, (low, high) in intervals.items() if low <= timestamp <= high]
                if not keys:
                    continue
                try:
                    lon, lat = float(row[x]), float(row[y])
                    invalid = not (-180 <= lon <= 180 and -90 <= lat <= 90)
                except ValueError:
                    invalid = True
                maybe = not invalid and x0 <= lon <= x1 and y0 <= lat <= y1
                nominal = bool(maybe and aoi.covers(Point(lon, lat)))
                lake_point = bool(nominal and lake.covers(Point(lon, lat)))
                for k in keys:
                    point_counts[k]["nationwide"] += 1
                    point_counts[k]["invalid"] += int(invalid)
                    point_counts[k]["nominal"] += int(nominal)
                    point_counts[k]["lake"] += int(lake_point)
    return dict(source=AIS, etag=tag, bytes_accepted=accepted, object_size=expected_size,
                prefix_sha256=digest.hexdigest(), decoded_rows=row_count, complete_frame=codec.eof,
                utc_min=min_time.isoformat() + "Z", utc_max=max_time.isoformat() + "Z", time_decreases=decreases,
                all_day_evidence=False, windows=point_counts, identity_or_position_rows_written=0)


def run():
    aoi, catalog = archive_screen()
    with ThreadPoolExecutor(2) as pool:
        check = pool.submit(port_admission)
        lake, asset = rf_and_lake(aoi)
        prefix = prefix_admission(aoi, lake)
        port = check.result()
    return dict(rf_inject_catalog=catalog, dec07_footprint_wsen=aoi.bounds, dec07=asset, dec07_point_prefix=prefix,
                port_transport=port, detector_eligible=False)


if __name__ == "__main__":
    result = run()
    with Path(__file__).with_name("rf_inject_2024_scope.json").open("x", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False), flush=True)
