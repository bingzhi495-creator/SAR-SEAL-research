"""Check observed NORSE2019 SailBuoy GPS against C3A7 and public raw delivery."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlsplit

import requests
from shapely.geometry import Point, Polygon, shape
from shapely.ops import transform

MET = "https://zenodo.org/api/records/3898556"
ASF = "https://cmr.earthdata.nasa.gov/search/granules.json"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
RF = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
RAW = "S1B_IW_RAW__0SDV_20190612T060335_20190612T060407_016659_01F5A8_C3A7"
SLC = "S1B_IW_SLC__1SDV_20190612T060338_20190612T060405_016659_01F5A8_5C2B"
GRD = "S1B_IW_GRDH_1SDV_20190612T060339_20190612T060404_016659_01F5A8_EEAF"
UIDS = {"RAW": "G1618568750-ASF", "SLC": "G1618581577-ASF", "GRD": "G1618578056-ASF"}
CDSE_ID = "660b7135-397e-52b1-b037-7e443d88f23d"
NEAR_TIME = timedelta(minutes=2)


def read(url, cap, params=None, sample=False):
    with requests.Session() as session:
        session.auth = lambda request: request
        headers = {"Range": "bytes=0-127", "Accept-Encoding": "identity"} if sample else {}
        with session.get(
            url, params=params, headers=headers, stream=True, timeout=(10, 19),
            allow_redirects=False,
        ) as response:
            prefix = response.raw.read(cap + 1, decode_content=True)
            body = prefix[:cap]
            return body, {
                "requested_url": requests.Request("GET", url, params=params).prepare().url,
                "status": response.status_code,
                "bytes_read": len(prefix),
                "bounded_prefix_truncated": len(prefix) > cap,
                "sha256_of_all_read_bytes": sha256(prefix).hexdigest(),
                "content_range": response.headers.get("Content-Range"),
                "redirect_status_and_host_only": [
                    [entry.status_code, urlsplit(entry.headers.get("Location", "")).hostname]
                    for entry in (*response.history, response)
                    if entry.is_redirect
                ],
                "final_host": urlsplit(response.url).hostname,
                "zip_member_header_delivered": bool(
                    response.status_code == 206
                    and response.headers.get("Content-Range", "").startswith("bytes 0-127/")
                    and body.startswith(b"PK\x03\x04")
                ),
            }


def full_json(url, params=None, cap=110_000):
    body, receipt = read(url, cap, params=params)
    if receipt["status"] != 200 or receipt["bounded_prefix_truncated"]:
        raise RuntimeError(f"Incomplete public catalogue response at {url}")
    return json.loads(body), receipt


def gprmc_positions(body):
    parsed = []
    codes = {"numeric_records": 0, "records_with_both_hemispheres_blank": 0, "in_geographic_sanity_rectangle": 0}
    def degrees(text, hemisphere):
        coordinate = float(text)
        deg, minutes = divmod(abs(coordinate), 100)
        if minutes >= 60:
            raise ValueError("Invalid NMEA minutes")
        if hemisphere in ("S", "W") or coordinate < 0:
            return -(deg + minutes / 60)
        return deg + minutes / 60
    for line in body.splitlines():
        cols = [part.strip() for part in line.decode("ascii").split(",")]
        if len(cols) != 13:
            continue
        try:
            time = datetime.strptime(cols[9] + cols[1], "%d%m%y%H%M%S.%f").replace(tzinfo=timezone.utc)
            lon, lat = degrees(cols[5], cols[6]), degrees(cols[3], cols[4])
        except ValueError:
            continue
        codes["numeric_records"] += 1
        codes["records_with_both_hemispheres_blank"] += not cols[4] and not cols[6]
        if not 0.5 <= lon <= 5.5 or not 58 <= lat <= 62:
            continue
        codes["in_geographic_sanity_rectangle"] += 1
        parsed.append((time, Point(lon, lat)))
    return parsed, codes | {"lines_total": len(body.splitlines())}


def official_siblings(product, concept):
    data, proof = full_json(ASF, {"concept_id": concept})
    entry, = data["feed"]["entry"]
    assert entry["id"] == concept
    assert entry["title"] in (RAW + "-RAW", SLC + "-SLC", GRD + "-GRD_HD")
    coord = [float(value) for value in entry["polygons"][0][0].split()]
    footprint = Polygon(list(zip(coord[1::2], coord[0::2]))).buffer(0)
    fact = {
        "product": product, "concept_id": concept, "title": entry["title"], "query_receipt": proof,
        "start_utc": entry["time_start"], "end_utc": entry["time_end"],
    }
    return fact, footprint


def position_margin_m(area, point):
    from math import cos, radians

    longitude_scale = 111_200 * cos(radians(point.y))
    latitude_scale = 111_200
    boundary = transform(
        lambda x, y: (
            [(value - point.x) * longitude_scale for value in x],
            [(value - point.y) * latitude_scale for value in y],
        ),
        area.boundary,
    )
    return round(boundary.distance(Point(0, 0)), 1)


def run():
    record, metadata = full_json(MET)
    assert record["metadata"]["license"]["id"] == "cc-by-4.0"
    file, = [row for row in record["files"] if row["key"] == "GPRMC2.txt"]
    assert file["size"] == 775_094
    body, gps_proof = read(file["links"]["self"], 790_000)
    assert gps_proof["status"] == 200 and len(body) == file["size"]
    places, decoded = gprmc_positions(body)
    with ThreadPoolExecutor(max_workers=6) as pool:
        product_future = pool.map(lambda item: official_siblings(*item), UIDS.items())
        official, cdse_proof = full_json(f"{CDSE}({CDSE_ID})")
        assert official["Name"] == RAW + ".SAFE"
        cdse_poly = shape(official["GeoFootprint"]).buffer(0)
        twins = list(product_future)
        cds = f"https://download.dataspace.copernicus.eu/odata/v1/Products({CDSE_ID})/$value"
        asf = f"https://datapool.asf.alaska.edu/RAW/SB/{RAW}.zip"
        public = RF + "s1b-iw-raw-s-vv-20190612t060335-20190612t060407-016659-01f5a8.zarr/zarr.json"
        urls = (("CDSE_OData", cds), ("ASF_DataPool", asf), ("ESA_RFInject_VV", public))
        admission = dict(pool.map(
            lambda item: (item[0], read(item[1], 2048, sample=True)[1]), urls
        ))

    dt = lambda value: datetime.fromisoformat(value.replace("Z", "+00:00"))
    start = dt(official["ContentDate"]["Start"])
    stop = dt(official["ContentDate"]["End"])
    asf_poly = twins[0][1]
    within_cdse = [(t, place) for t, place in places if start <= t <= stop and cdse_poly.covers(place)]
    if not within_cdse:
        raise RuntimeError("The reported independent single-boat overlap could not be reproduced")
    observations = []
    for stamp, point in within_cdse:
        observations.append({
            "utc": stamp.isoformat(),
            "seconds_after_cdse_product_start": (stamp - start).total_seconds(),
            "seconds_before_cdse_product_end": (stop - stamp).total_seconds(),
            "inside_asf_raw_nominal_footprint": asf_poly.covers(point),
            "approx_margin_to_cdse_raw_nominal_footprint_boundary_m": position_margin_m(cdse_poly, point),
            "inside_asf_slc_nominal_footprint": twins[1][1].covers(point),
            "inside_asf_grd_nominal_footprint": twins[2][1].covers(point),
            "inside_asf_slc_product_time_interval": dt(twins[1][0]["start_utc"]) <= stamp <= dt(twins[1][0]["end_utc"]),
        })
    near_places = [t for t, point in places if start - NEAR_TIME <= t <= stop + NEAR_TIME and cdse_poly.covers(point)]
    return {
        "source_licence": "CC BY 4.0", "gps_archive": metadata,
        "gps_file": gps_proof | decoded,
        "north_and_east_sign_inferred_from_north_sea_field_location_when_blank": True,
        "cdse_raw": cdse_proof | {"scientific_product_id": CDSE_ID, "start_utc": start.isoformat(), "stop_utc": stop.isoformat()},
        "science_lineage": [fact for fact, _ in twins],
        "one_sailbuoy_gps_records_in_product_time_and_nominal_footprint": observations,
        "same_product_footprint_gps_records_in_2_minute_padded_interval": len(near_places),
        "same_product_footprint_unique_gps_times_in_2_minute_padded_interval": len(set(near_places)),
        "anonymous_raw_access": admission,
        "exact_burst_pixel_time_or_measured_rd_confirmed": False,
        "whole_area_vessel_truth_confirmed": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    args.receipt.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf-8")
