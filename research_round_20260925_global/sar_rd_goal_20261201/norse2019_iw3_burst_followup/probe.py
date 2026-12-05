"""Bounded, anonymous NORSE2019 raw access, burst timing, and focused VV read."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
from urllib.parse import urlsplit
from xml.etree import ElementTree
import zlib

import numpy as np
import requests
from scipy.interpolate import LinearNDInterpolator
from shapely.geometry import Polygon, shape
import tifffile


PRIOR = runpy.run_path(str(Path(__file__).resolve().parent.parent / "norse2019_sailbuoy_c3a7_reference" / "probe.py"))
CMR = "https://cmr.earthdata.nasa.gov/search/granules"
DATA_POOL = f"https://datapool.asf.alaska.edu/RAW/SB/{PRIOR['RAW']}.zip"
BURSTS = "https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts"
BURST_BASE = f"https://sentinel1-burst.asf.alaska.edu/{PRIOR['SLC']}/IW3/VV/6"
GRD_BASE = f"https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2019/6/12/IW/DV/{PRIOR['GRD']}/"
BURST_ID = "G3053716978-ASF"
ESA_ID = "de671dc4-6312-4b39-b3c2-9413cd517c1a"
GPS_TIME = "2019-06-12T06:03:36.100000+00:00"
BASE_FILTER = (
    "ContentDate/Start ge 2019-06-12T06:03:50Z and ContentDate/Start le 2019-06-12T06:04:00Z "
    "and PlatformSerialIdentifier eq 'B' and PolarisationChannels eq 'VV' "
    "and BurstId eq 15753 and DatatakeID eq 128424"
)


def dt(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def fetch(url, cap, *, params=None, method="GET", span=None, etag=None):
    headers = {"Accept-Encoding": "identity"}
    if span is not None:
        headers["Range"] = f"bytes={span[0]}-{span[1]}"
    if etag is not None:
        headers["If-Match"] = etag
    with requests.Session() as session:
        session.auth = lambda request: request
        with session.request(method, url, params=params, headers=headers, allow_redirects=False,
                             timeout=(8, 17), stream=True) as response:
            body = response.raw.read(cap + 1, decode_content=True)
            link = response.headers.get("Location", "")
            result = {
                "url": response.url, "method": method, "http_status": response.status_code,
                "body_bytes": len(body), "body_sha256": sha256(body).hexdigest(),
                "content_range": response.headers.get("Content-Range"),
                "redirect_host": urlsplit(link).hostname,
            }
            if span is not None:
                result["requested_range"] = list(span)
            return body[:cap], result, link, response.headers.get("ETag")


def json_fetch(url, params, cap):
    body, receipt, _, _ = fetch(url, cap, params=params)
    if receipt["http_status"] != 200 or receipt["body_bytes"] > cap:
        raise RuntimeError(f"Expected complete anonymous JSON at {url}")
    return json.loads(body), receipt


def raw_chain():
    head = fetch(DATA_POOL, 1200, span=(0, 127))
    canonical = head[2]
    url = urlsplit(canonical)
    assert head[1]["http_status"] == 307
    assert url.scheme == "https" and url.netloc == "sentinel1.asf.alaska.edu" and not url.query
    assert url.path == f"/RAW/SB/{PRIOR['RAW']}.zip"
    head_next = fetch(canonical, 1200, method="HEAD", span=(0, 127))
    raw_next = fetch(canonical, 1200, span=(0, 127))
    return {
        "asf_datapool": head[1], "asf_distribution_get": raw_next[1], "asf_distribution_head": head_next[1],
        "science_zip_or_measurement_bytes": 0,
    }


def burst_sources():
    search = {
        "collection_concept_id": "C2709161906-ASF",
        "temporal": "2019-06-12T06:03:05Z,2019-06-12T06:04:35Z",
        "bounding_box": "0.5,59,5.5,61",
        "page_size": 100,
    }
    search_rows, asf_receipt = json_fetch(CMR + ".json", search, 245_000)
    detail, detail_receipt = json_fetch(CMR + ".umm_json", {"concept_id": BURST_ID}, 10_000)
    details, = detail["items"]
    attrs = {field["Name"]: field["Values"][0] for field in details["umm"]["AdditionalAttributes"]}
    assert details["meta"]["concept-id"] == BURST_ID
    assert attrs["BURST_INDEX"] == "6" and attrs["SUBSWATH_NAME"] == "IW3"
    query = {"$filter": BASE_FILTER + f" and ParentProductName eq '{PRIOR['SLC']}.SAFE'",
             "$top": 10, "$count": "true"}
    cdse, cdse_receipt = json_fetch(BURSTS, query, 20_000)
    assert len(cdse["value"]) == cdse["@odata.count"] == 3
    esa, = [row for row in cdse["value"] if row["Id"] == ESA_ID]
    assert esa["PlatformSerialIdentifier"] == "B" and esa["SwathIdentifier"] == "IW3"
    assert esa["ParentProductName"] == PRIOR["SLC"] + ".SAFE"
    assert esa["BurstId"] == 15753 and esa["DatatakeID"] == 128424
    assert dt(attrs["AZIMUTH_TIME"] + "Z") == dt(esa["AzimuthTime"])
    return search_rows["feed"]["entry"], attrs, cdse["value"], esa, {
        "asf_full_search": asf_receipt, "asf_burst_umm": detail_receipt, "cdse_exact_burst_query": cdse_receipt,
    }


def focused_transfer(esa):
    file = esa["S3Path"].rsplit("/", 1)[1].replace(".tiff", ".xml")
    parent = esa["ParentProductName"]
    uid = esa["ParentProductId"]
    cdse_xml = (
        f"https://download.dataspace.copernicus.eu/odata/v1/Products({uid})"
        f"/Nodes({parent})/Nodes(annotation)/Nodes({file})/$value"
    )
    object_xml = "https://eodata.dataspace.copernicus.eu" + esa["S3Path"].replace("/measurement/", "/annotation/").replace(".tiff", ".xml")
    endpoints = {"asf_burst_xml": BURST_BASE + ".xml", "asf_burst_tiff": BURST_BASE + ".tiff",
                 "cdse_odata_annotation": cdse_xml, "cdse_object_annotation": object_xml}
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(lambda item: (item[0], fetch(item[1], 1200, span=(0, 127))[1]), endpoints.items()))


def osg_area(entry):
    coordinates = [float(value) for value in entry["polygons"][0][0].split()]
    return Polygon(list(zip(coordinates[1::2], coordinates[0::2]))).buffer(0)


def temporal_evidence(track, point, rows, attrs, cds_rows, esa):
    candidates = [row for row in rows if row.get("polygons") and "_VV_" in row.get("title", "")
                  and osg_area(row).covers(point)]
    hit, = candidates
    assert hit["id"] == BURST_ID
    cdse = [row["Id"] for row in cds_rows if shape(row["GeoFootprint"]).covers(point)]
    assert cdse == [ESA_ID]
    area = shape(esa["GeoFootprint"])
    start = dt(esa["ContentDate"]["Start"])
    end = dt(esa["ContentDate"]["End"])
    asf_end = dt(hit["time_end"])
    in_footprint = sorted(set(time for time, p in track if area.covers(p)))
    previous = max(time for time in in_footprint if time < start)
    following = min(time for time in in_footprint if time > end)
    return {
        "asf_granule_search_total": len(rows), "asf_vv_catalogue_bursts_covering_previous_gps": len(candidates),
        "asf_burst_id": BURST_ID, "asf_burst_index": int(attrs["BURST_INDEX"]),
        "cdse_burst_id": ESA_ID, "cdse_iw_swaths_covering_previous_gps_in_exact_cycle": len(cdse),
        "relative_burst": 15753, "subswath": "IW3", "polarization": "VV",
        "zero_doppler_focused_first_line_utc": esa["AzimuthTime"],
        "cdse_observation_start": esa["ContentDate"]["Start"], "cdse_observation_end": esa["ContentDate"]["End"],
        "asf_catalogue_start": hit["time_start"], "asf_catalogue_end": hit["time_end"],
        "gps_same_cdse_burst_footprint_times_total": len(in_footprint),
        "gps_same_footprint_and_cdse_observation_interval": sum(start <= time <= end for time in in_footprint),
        "gps_same_footprint_and_longer_asf_catalogue_interval": sum(start <= time <= asf_end for time in in_footprint),
        "nearest_gps_before": previous.isoformat(), "nearest_gps_after": following.isoformat(),
        "seconds_before_observation_start": (start - previous).total_seconds(),
        "seconds_after_observation_end": (following - end).total_seconds(),
        "gps_bracket_duration_seconds": (following - previous).total_seconds(),
    }


def range_tiff(url, first, count, etag=None):
    last = first + count - 1
    data, proof, _, version = fetch(url, count, span=(first, last), etag=etag)
    if (proof["http_status"] != 206 or proof["body_bytes"] != count or
            not proof["content_range"].startswith(f"bytes {first}-{last}/") or
            not version or (etag and etag != version)):
        raise RuntimeError("Public GRD returned unexpected data version or byte range")
    return data, proof, version


def measured_grd(point):
    manifest, proof, _, _ = fetch(GRD_BASE + "manifest.safe", 42_000)
    assert proof["http_status"] == 200 and proof["body_bytes"] == len(manifest)
    tree = ElementTree.fromstring(manifest)
    parent, = [item.get("name").rsplit("/", 1)[-1] for item in tree.iter()
               if item.tag.rsplit("}", 1)[-1] == "resource" and item.get("role") == "Level-0 Product"]
    assert parent == PRIOR["RAW"] + ".SAFE"
    url = GRD_BASE + "measurement/iw-vv.tiff"
    data, header_receipt, version = range_tiff(url, 0, 131_072)
    with tifffile.TiffFile(BytesIO(data)) as file:
        p = file.pages[0]
        assert file.byteorder == "<" and p.dtype == np.dtype("uint16") and p.is_tiled
        assert p.geotiff_tags["GeographicTypeGeoKey"] == 4326
        assert p.compression in (8, 32946) and p.predictor == 1
        assert p.tags["GDAL_NODATA"].value == "0"
        offsets, counts = p.dataoffsets, p.databytecounts
        height, width = p.tilelength, p.tilewidth
        grid_shape = p.shape
        ties = np.reshape(p.tags["ModelTiepointTag"].value, (-1, 6))
    invert = LinearNDInterpolator(ties[:, [3, 4]], ties[:, [0, 1]])
    cols_rows = invert([(point.x, point.y)])[0]
    if not np.isfinite(cols_rows).all():
        raise ValueError("Historic point outside public tiepoint interpolation hull")
    x, y = np.rint(cols_rows).astype(int)
    yy, xx = np.mgrid[y - 10:y + 11, x - 10:x + 11]
    yy, xx = yy.ravel(), xx.ravel()
    assert xx.min() >= 0 and xx.max() < grid_shape[1] and yy.min() >= 0 and yy.max() < grid_shape[0]
    across = (grid_shape[1] + width - 1) // width
    index = yy // height * across + xx // width
    wanted = sorted(set(index))
    if sum(counts[which] for which in wanted) > 3_700_000:
        raise ValueError("Public GRD spot read exceeds its measurement budget")
    values = np.zeros(xx.shape, dtype=np.uint16)
    receipts = []
    for tile in wanted:
        compressed, receipt, _ = range_tiff(url, offsets[tile], counts[tile], version)
        receipts.append(receipt)
        unpacker = zlib.decompressobj()
        plain = unpacker.decompress(compressed, 2 * height * width + 1)
        assert unpacker.eof and len(plain) == 2 * height * width
        decoded = np.frombuffer(plain, dtype="<u2").reshape(height, width)
        selects = index == tile
        values[selects] = decoded[yy[selects] % height, xx[selects] % width]
    return {
        "same_take_grd_product": PRIOR["GRD"], "manifest_confirmed_raw_parent": parent,
        "polarization": "VV", "full_resolution_array_shape": list(grid_shape), "requested_spot_shape": [21, 21],
        "valid_measured_focused_samples": int((values > 0).sum()), "spot_pose_verified_at_acquisition": False,
        "source_manifest": proof, "tiff_header": header_receipt, "tiff_measurement_ranges": receipts,
        "tiff_total_range_bytes": header_receipt["body_bytes"] + sum(r["body_bytes"] for r in receipts),
    }


def run():
    with ThreadPoolExecutor(max_workers=4) as pool:
        raw = pool.submit(raw_chain)
        sources = pool.submit(burst_sources)
        gps, gps_receipt = PRIOR["read"](PRIOR["MET"] + "/files/GPRMC2.txt/content", 790_000)
        assert gps_receipt["status"] == 200 and gps_receipt["bytes_read"] == 775_094
        track, _ = PRIOR["gprmc_positions"](gps)
        point, = [position for time, position in track if time.isoformat() == GPS_TIME]
        grd = pool.submit(measured_grd, point)
        rows, attrs, cdse, esa, metadata_proof = sources.result()
        delivery = pool.submit(focused_transfer, esa)
        return {
            "gps_source": gps_receipt, "catalogue_responses": metadata_proof,
            "burst_temporal_and_spatial_support": temporal_evidence(track, point, rows, attrs, cdse, esa),
            "raw_access": raw.result(), "slc_access": delivery.result(), "focused_grd_spot": grd.result(),
            "new_direct_synchronous_burst_ship_references": 0, "raw_rd_measured": False,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    args.receipt.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf-8")
