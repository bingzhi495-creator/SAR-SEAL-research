"""Bounded alternate AIS intake evidence for a fixed public Baltic RFInject granule."""
from argparse import ArgumentParser
import csv
import datetime as dt
import hashlib
from io import StringIO
import json
from pathlib import Path
import struct
import zlib

import requests
from shapely.geometry import Point, Polygon

STEM = "S1A_IW_RAW__0SDV_20250724T045956_20250724T050028_060221_077BCD_5996"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
FILENAME = "https://s3.eu-central-1.amazonaws.com/aisdata.ais.dk/aisdk-2025-07-24.zip"
ZIP_SIZE = 789080305
PREFIX_SIZE = 262144
CATALOGUE_LIMIT = 65536
HERE = Path(__file__).resolve().parent


def geometry(session):
    params = {"provider": "ASF", "producer_granule_id": STEM, "page_size": 2}
    with session.get(CMR, params=params, stream=True, timeout=(5, 12), allow_redirects=False) as response:
        response.raise_for_status()
        body = response.raw.read(CATALOGUE_LIMIT + 1)
    if not 0 < len(body) <= CATALOGUE_LIMIT:
        raise ValueError("The NASA catalogue reply exceeded its bound")
    data = json.loads(body)
    options, ranges, ids = [], [], []
    for item in data["items"]:
        q = item["umm"]
        p, = q["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
        options.append([(x["Longitude"], x["Latitude"]) for x in p["Boundary"]["Points"]])
        ranges.append(q["TemporalExtent"]["RangeDateTime"])
        ids.append(item["meta"]["concept-id"])
    if data["hits"] != 2 or options[0] != options[1] or ranges[0] != ranges[1]:
        raise ValueError("The two authoritative granule records differ or are missing")
    footprint = Polygon(options[0])
    if not footprint.is_valid:
        raise ValueError("Nominal L0 footprint is invalid")
    return footprint, {"coordinates_lon_lat": options[0], "range_utc": ranges[0],
                       "catalogue_body_bytes": len(body), "concept_ids": sorted(ids),
                       "minimum_longitude_east": footprint.bounds[0],
                       "CRHT_east_limit_east": 17,
                       "CRHT_geographic_intersection": footprint.bounds[0] <= 17.}


def bounded_prefix(session, polygon, time_range):
    h = {"Range": f"bytes=0-{PREFIX_SIZE-1}", "Accept-Encoding": "identity"}
    with session.get(FILENAME, headers=h, stream=True, timeout=(5, 12), allow_redirects=False) as response:
        size = response.headers.get("Content-Length")
        cr = response.headers.get("Content-Range")
        etag = response.headers.get("ETag")
        if (response.status_code, cr, size) != (
                206, f"bytes 0-{PREFIX_SIZE-1}/{ZIP_SIZE}", str(PREFIX_SIZE)) or not etag:
            raise ValueError(f"Exact Danish source ZIP range refused ({response.status_code})")
        data = response.raw.read(PREFIX_SIZE + 1)
    if len(data) != PREFIX_SIZE or data[:4] != b"PK\x03\x04":
        raise ValueError("Missing or shorter ZIP local-header response")
    _,method = struct.unpack_from("<HH", data, 6)
    name, extra = struct.unpack_from("<HH", data, 26)
    if method != 8:
        raise ValueError("ZIP member is not DEFLATE")
    offset = 30 + name + extra
    member = data[30:30+name].decode("utf-8")
    if "2025-07-24" not in member or offset >= PREFIX_SIZE:
        raise ValueError("ZIP member fails the expected date or prefix boundary")
    decoder = zlib.decompressobj(-15)
    plain = decoder.decompress(data[offset:], 8 * 1024**2)
    if decoder.unconsumed_tail:
        raise ValueError("Archive prefix hits the decompression cap")
    complete,sep,_ = plain.rpartition(b"\n")
    if not sep:
        raise ValueError("The verified prefix has no complete rows")
    rows = csv.reader(StringIO(complete.decode("utf-8-sig")))
    heading = next(rows)
    stamp, lat, lon = (heading.index(x) for x in ("# Timestamp", "Latitude", "Longitude"))
    a,b = [dt.datetime.fromisoformat(time_range[k].replace("Z","+00:00"))
           for k in ("BeginningDateTime", "EndingDateTime")]
    center = a + (b-a)/2
    earliest = latest = previous = None
    adjacent_timestamp_reversals = 0
    geographic = close30 = close60 = fine_points = used = 0
    for r in rows:
        used += 1
        when = dt.datetime.strptime(r[stamp], "%d/%m/%Y %H:%M:%S").replace(tzinfo=dt.timezone.utc)
        adjacent_timestamp_reversals += previous is not None and when < previous
        previous = when
        earliest = min(earliest, when) if earliest is not None else when
        latest = max(latest, when) if latest is not None else when
        lonlat = (float(r[lon]),float(r[lat]))
        fine = -180 < lonlat[0] < 180 and -90 < lonlat[1] < 90
        fine_points += fine
        if not fine or not polygon.covers(Point(*lonlat)):
            continue
        geographic += 1
        lag = abs((when-center).total_seconds())
        close30 += lag <= 30
        close60 += lag <= 60
    return {"range": cr, "etag": etag, "local_header_bytes": offset, "body_bytes": len(data),
            "member_name": member, "prefix_SHA256": hashlib.sha256(data).hexdigest(),
            "adjacent_timestamp_reversals": adjacent_timestamp_reversals,
            "timestamps_nondecreasing_in_prefix": adjacent_timestamp_reversals == 0,
            "complete_prefix_rows": used, "geographically_valid_rows": fine_points,
            "earliest_prefix_timestamp": earliest.isoformat(), "latest_prefix_timestamp": latest.isoformat(),
            "rows_in_nominal_footprint_at_any_prefix_time": geographic,
            "rows_in_nominal_footprint_within_30_seconds_of_acquisition_midpoint": close30,
            "rows_in_nominal_footprint_within_60_seconds_of_acquisition_midpoint": close60,
            "prefix_time_extent_contains_acquisition": earliest <= center <= latest,
            "complete_member_crc_available_in_this_read": False, "complete_member_decoded": decoder.eof,
            "scope": "prefix only; no assertion about unqueried records"}


def run():
    with requests.Session() as session:
        session.trust_env = False
        session.headers["Accept-Encoding"] = "identity"
        poly, cmr = geometry(session)
        try:
            prefix = bounded_prefix(session, poly, cmr["range_utc"])
        except (ValueError, requests.RequestException, zlib.error) as exc:
            prefix = {"status": "incomplete", "error": type(exc).__name__, "reason": str(exc)[:170]}
    return {"granule": STEM, "nominal_CMR": cmr, "official_ZIP_prefix": prefix,
            "real_radar_signal_bytes": 0, "frozen_data_read": False,
            "observed_AIS_position_rows_saved": 0, "formal_confirmation_scored": False}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE/"access.json")
    args = p.parse_args()
    result = run()
    with args.output.open("x", encoding="utf8") as out:
        json.dump(result, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps(result, allow_nan=False), flush=True)

