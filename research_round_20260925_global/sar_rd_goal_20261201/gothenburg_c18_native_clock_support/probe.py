#!/usr/bin/env python3
"""Anonymous bounded support audit for one commercial civil Gothenburg collect."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
import math
import re
import struct
import xml.etree.ElementTree as ET
import zlib

import numpy as np
from pyproj import Transformer
import requests
import shapely
from shapely.geometry import Polygon
from shapely.ops import transform
import tifffile

CAPELLA = "https://capella-open-data.s3.us-west-2.amazonaws.com/"
TIMELINE = ("stac/capella-open-data-by-datetime/capella-open-data-2026/"
            "capella-open-data-2026-11/capella-open-data-2026-11-21/")
TYPES = ("CPHD", "GEC", "GEO", "SICD", "SIDD", "SLC")
COLLECT = "e2fb1150-5b7a-4b44-97e5-8b392e99d7c9"
LIGHT_SPEED = 299792458
UTM = Transformer.from_crs(4326, 32632, always_xy=True)
ECEF = Transformer.from_crs(4979, 4978, always_xy=True)
HEIGHTS_M = (-20, 0, 20, 40, 60)
REFERENCES = {
    "2026_official_water_g_k": (
        "https://ufs.sjofartsverket.se/en/Current/NoticeDetails?from=products&notice=20456",
        ((56.970, 42.150), (56.966, 42.148), (56.950, 42.170),
         (57.014, 42.194), (57.012, 42.187))),
    "2018_official_water_n_q": (
        "https://ufs.sjofartsverket.se/pdf/2018/723EN.pdf#page=9",
        ((56.601, 42.132), (56.605, 42.124), (56.721, 42.136), (56.717, 42.145))),
}


def get(url, *, fields=None, offset=None, length=200000):
    headers = {"Accept-Encoding": "identity"}
    if offset is not None:
        headers["Range"] = f"bytes={offset}-{offset + length - 1}"
    with requests.Session() as session:
        session.auth = lambda request: request
        with session.get(url, params=fields, headers=headers, stream=True,
                         timeout=(12, 18)) as response:
            response.raise_for_status()
            body = response.raw.read(length + 1, decode_content=True)
            if len(body) > length:
                raise ValueError("Reply exceeds explicit limit")
            receipt = {"source": response.url, "status": response.status_code,
                       "bytes": len(body), "sha256": sha256(body).hexdigest()}
            if offset is not None:
                content_range = response.headers.get("Content-Range", "")
                if (response.status_code != 206 or len(body) != length or
                        not content_range.startswith(f"bytes {offset}-{offset + length - 1}/")):
                    raise ValueError("Exact range response required")
                receipt["range"] = content_range
            return body, receipt


def stac(kind):
    stem = f"CAPELLA_C18_SP_{kind}_HH_20261121061139_20261121061239"
    b, receipt = get(CAPELLA + TIMELINE + stem + "/" + stem + ".json", length=22000)
    obj = json.loads(b)
    prop = obj["properties"]
    if prop["capella:collect_id"] != COLLECT:
        raise ValueError("Product is outside the one declared collect")
    return obj, {**receipt, "properties": {key: prop[key]
                for key in ("start_datetime", "datetime", "end_datetime", "sar:product_type")}}


def parse_utc(timestamp):
    microsecond = re.sub(r"(\.\d{6})\d+(?=Z$)", r"\1", timestamp)
    return datetime.fromisoformat(microsecond.replace("Z", "+00:00"))


def element(root, path):
    return root.find("/".join("{*}" + part for part in path.split("/")))


def text(root, path):
    return element(root, path).text


def nitf_xml(obj, product):
    url = obj["assets"]["HH"]["href"]
    b, header = get(url, offset=0, length=512)
    if b[:9] != b"NITF02.10" or b[360:363] != b"001" or b[379:391] != b"000000000001":
        raise ValueError("Expected one NITF image, one DES, and no intervening segments")
    total = int(b[342:354])
    header_size = int(b[354:360])
    image_header = int(b[363:369])
    image_size = int(b[369:379])
    des_header = int(b[391:395])
    xml_size = int(b[395:404])
    xml_offset = header_size + image_header + image_size + des_header
    if xml_offset + xml_size != total or not 0 < xml_size < 800000:
        raise ValueError("The XML must be the known final bounded NITF data extension")
    data, xml_receipt = get(url, offset=xml_offset, length=xml_size)
    root = ET.fromstring(data)
    if root.tag.rsplit("}", 1)[-1] != product:
        raise ValueError("Unexpected embedded product metadata")
    return root, {"file_header": header, "embedded_xml": xml_receipt,
                  "image_subheader_IDATIM": b[header_size + 12:header_size + 26].decode("ascii")}


def geographic_points():
    found = {}
    for name, (url, coordinates) in REFERENCES.items():
        points = [(11 + x / 60, 57 + y / 60) for x, y in coordinates]
        polygon = Polygon(points)
        fixed = points + [tuple(polygon.centroid.coords[0])]
        ecef = np.array([ECEF.transform(x, y, h) for x, y in fixed for h in HEIGHTS_M])
        found[name] = (url, polygon, ecef)
    return found


def cp_profile(obj, sicd, references):
    url = obj["assets"]["HH"]["href"]
    start, h_receipt = get(url, offset=0, length=1024)
    header = start.split(b"\x0c", 1)[0].decode("ascii")
    if not header.startswith("CPHD/1.1.0"):
        raise ValueError("Unexpected CPHD version")
    offset = {k: int(v) for k, v in re.findall(r"^([A-Z_]+) := (\d+)$", header, re.M)}
    b, xml_receipt = get(url, offset=offset["XML_BLOCK_BYTE_OFFSET"],
                         length=offset["XML_BLOCK_SIZE"])
    root = ET.fromstring(b)
    data = element(root, "Data")
    dtype = text(data, "SignalArrayFormat")
    channel = element(data, "Channel")
    n_rows = int(text(channel, "NumVectors"))
    n_samples = int(text(channel, "NumSamples"))
    npvp = int(text(data, "NumBytesPVP"))
    if dtype != "CI4" or element(channel, "CompressedSignalSize") is not None:
        raise ValueError("Expected uncompressed complex int16 pairs")
    keys = ("TxTime", "RcvTime", "TxPos", "RcvPos", "SRPPos", "TOA1", "TOA2", "FX1", "FX2", "SIGNAL")
    pvp_meta = element(root, "PVP")
    fields = {key: int(text(pvp_meta, key + "/Offset")) * 8 for key in keys}
    pvp_start = offset["PVP_BLOCK_BYTE_OFFSET"] + int(text(channel, "PVPArrayByteOffset"))
    signal_start = offset["SIGNAL_BLOCK_BYTE_OFFSET"] + int(text(channel, "SignalArrayByteOffset"))
    sicd_epoch = parse_utc(text(sicd, "Timeline/CollectStart"))
    cp_epoch_iso = text(root, "Global/Timeline/CollectionStart")
    time_shift = (parse_utc(cp_epoch_iso) - sicd_epoch).total_seconds()
    arp = element(sicd, "Position/ARPPoly")
    xyz_coefficients = [[float(term.text) for term in element(arp, dim)] for dim in "XYZ"]
    if any([int(c.get("exponent1")) for c in part] != list(range(len(part))) for part in arp):
        raise ValueError("SICD polynomial coefficients must be ordered")
    fixed = [0, n_rows // 2, n_rows - 1]
    subsets = {f"fraction_{fraction:.1f}":
               [round(fraction * (n_rows - 1)) + delta for delta in (-3, 0, 3)]
               for fraction in (.1, .5, .9)}
    signal_rows = {i for subset in subsets.values() for i in subset}
    all_rows = sorted(signal_rows | set(fixed))

    def vector(i):
        raw, receipt = get(url, offset=pvp_start + i * npvp, length=npvp)
        readings = {}
        for key in keys:
            fmt = {**dict.fromkeys(("TxPos", "RcvPos", "SRPPos"), ">3d"),
                   "SIGNAL": ">q"}.get(key, ">d")
            unpacked = struct.unpack_from(fmt, raw, fields[key])
            readings[key] = np.asarray(unpacked) if len(unpacked) > 1 else unpacked[0]
        if readings["SIGNAL"] != 1:
            raise ValueError("The PVP marks this row as lacking a normal signal")
        tx, rx, srp = [readings[key] for key in ("TxPos", "RcvPos", "SRPPos")]
        mid = (tx + rx) / 2
        t = (readings["TxTime"] + readings["RcvTime"]) / 2
        alternative_t = t + time_shift
        compare = {}
        for name, value in (("common_relative_time", t), ("literal_cphd_xml_epoch", alternative_t)):
            prediction = np.array([np.polynomial.polynomial.polyval(value, c)
                                   for c in xyz_coefficients])
            compare[name] = float(np.linalg.norm(mid - prediction))
        poses = {}
        for name, (_, _, ecef) in references.items():
            delta = (np.linalg.norm(ecef - tx, axis=1) + np.linalg.norm(ecef - rx, axis=1)
                     - np.linalg.norm(tx - srp) - np.linalg.norm(rx - srp)) / LIGHT_SPEED
            margin = np.minimum(delta - readings["TOA1"], readings["TOA2"] - delta)
            poses[name] = {"positions_and_heights": len(delta),
                           "within_declared_pvp_toa": int(np.sum(margin >= 0)),
                           "minimum_toa_margin_microseconds": float(np.min(margin) * 1e6)}
        return {"vector": i, "pvp": receipt, "relative_ref_time_s": t,
                "arp_residual_m": compare,
                "literal_comparison_in_sicd_time_aperture": (
                    float(text(sicd, "ImageFormation/TStartProc")) <=
                    alternative_t <= float(text(sicd, "ImageFormation/TEndProc"))),
                "support": poses, "recorded_bandwidth_mhz":
                    (readings["FX2"] - readings["FX1"]) / 1e6}

    def read_signal(i):
        raw, receipt = get(url, offset=signal_start + i * n_samples * 4, length=n_samples * 4)
        samples = np.frombuffer(raw, dtype=">i2").reshape(-1, 2)
        return {"vector": i, "pairs": len(samples), "range": receipt,
                "nonzero_pairs": int(np.any(samples != 0, axis=1).sum())}

    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(vector, all_rows))
        signal = list(pool.map(read_signal, sorted(signal_rows)))
    return {"header": h_receipt, "xml": xml_receipt, "cp_xml_epoch": cp_epoch_iso,
            "comparison_epoch_difference_seconds": time_shift, "vector_count": n_rows,
            "complex_samples_per_vector": n_samples, "domain": text(root, "Global/DomainType"),
            "wave_groups": subsets, "pvp_checks": rows, "full_range_signal_checks": signal,
            "reference_height_test_m_ellipsoid": list(HEIGHTS_M)}


def geo_support(obj, references):
    url = obj["assets"]["HH"]["href"]
    head, receipt = get(url, offset=0, length=393216)
    with tifffile.TiffFile(BytesIO(head)) as tif:
        p = tif.pages[0]
        if (tif.byteorder != "<" or not p.is_tiled or p.compression != 8 or p.predictor != 1
                or p.dtype != np.dtype("uint16") or p.geotiff_tags["ProjectedCSTypeGeoKey"] != 32632
                or p.tags["GDAL_NODATA"].value != "0"):
            raise ValueError("Unexpected TIFF support convention")
        scale_x, scale_y, _ = p.tags["ModelPixelScaleTag"].value
        xpix, ypix, _, x, y, _ = p.tags["ModelTiepointTag"].value
        offsets, lengths = p.dataoffsets, p.databytecounts
        tile_x, tile_y = p.tilewidth, p.tilelength
        ny, nx = p.shape
    if xpix != 0 or ypix != 0:
        raise ValueError("Audit requires origin tie point")
    stride = math.ceil(nx / tile_x)
    all_checks, tile_bodies = {}, {}
    for name, (source, polygon, _) in references.items():
        geometry = transform(UTM.transform, polygon)
        minx, miny, maxx, maxy = geometry.bounds
        xx, yy = np.meshgrid(np.arange(math.ceil(minx / 2) * 2, maxx, 2),
                             np.arange(math.ceil(miny / 2) * 2, maxy, 2))
        inside = shapely.intersects_xy(geometry, xx, yy)
        col = np.floor((xx[inside] - x) / scale_x).astype(int)
        row = np.floor((y - yy[inside]) / scale_y).astype(int)
        if not (np.all((col >= 0) & (col < nx)) and np.all((row >= 0) & (row < ny))):
            raise ValueError("A fixed geometry extends outside declared raster samples")
        tile_indices = (row // tile_y) * stride + col // tile_x
        values = np.zeros(len(row), np.uint16)
        for key in set(map(int, tile_indices)):
            if key not in tile_bodies:
                if lengths[key] > 550000 or len(tile_bodies) >= 12:
                    raise ValueError("Bounded focused pixel budget reached")
                raw, tar = get(url, offset=offsets[key], length=lengths[key])
                img = np.frombuffer(zlib.decompress(raw), dtype="<u2").reshape(tile_y, tile_x)
                tile_bodies[key] = (img, tar)
            idx = tile_indices == key
            values[idx] = tile_bodies[key][0][row[idx] % tile_y, col[idx] % tile_x]
        all_checks[name] = {"chart_source": source, "grid_spacing_m": 2,
                            "sample_centers": len(values), "valid_nonzero": int(np.count_nonzero(values)),
                            "tiles_used": len(set(tile_indices))}
    return {"geotiff_header": receipt, "native_geo_pixel_spacing_m": [scale_x, scale_y],
            "fixed_geometries": all_checks,
            "range_headers": [entry[1] for entry in tile_bodies.values()]}


def optical_scope():
    near_start, near_stop = "2026-11-21T06:11:00Z", "2026-11-21T06:14:00Z"
    point = "OData.CSC.Intersects(area=geography'SRID=4326;POINT(11.945 57.703)')"
    cdse = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
    parameters = {"$count": "true", "$top": "30", "$select": "Name,ContentDate",
                  "$filter": f"Collection/Name eq 'SENTINEL-2' and ContentDate/Start ge {near_start} "
                             f"and ContentDate/Start le {near_stop} and {point}"}
    b, r1 = get(cdse, fields=parameters)
    near = json.loads(b)
    parameters["$filter"] = (
        "Collection/Name eq 'SENTINEL-2' and ContentDate/Start ge 2026-11-20T00:00:00Z "
        f"and ContentDate/Start lt 2026-11-24T00:00:00Z and {point}")
    b, r2 = get(cdse, fields=parameters)
    outer = json.loads(b)
    if len(outer["value"]) != outer["@odata.count"]:
        raise ValueError("Unexpected optical enumeration pagination")
    times = sorted({i["ContentDate"]["Start"] for i in outer["value"]})
    usgs = "https://landsatlook.usgs.gov/stac-server/search"
    landsat, r3 = get(usgs, fields={"bbox": "11.92,57.69,11.97,57.72",
                                   "datetime": near_start + "/" + near_stop,
                                   "collections": "landsat-c2l1", "limit": "10"})
    faq, r4 = get("https://trafiken.nu/goteborg/vanliga-fragor/", length=250000)
    return {"sentinel2_target_window": r1, "sentinel2_target_count": near["@odata.count"],
            "sentinel2_padded_window": r2, "sentinel2_padded_count": outer["@odata.count"],
            "sentinel2_closest_padded_sensing_start":
                min(times, key=lambda t: abs((parse_utc(t) - parse_utc(near_start)).total_seconds())),
            "landsat_target_window": r3,
            "landsat_target_count": json.loads(landsat)["numberMatched"],
            "regional_road_camera_own_faq": r4,
            "camera_operator_states_no_archive": b"arkiverar inga kamerabilder" in faq}


def main():
    with ThreadPoolExecutor(max_workers=6) as pool:
        bundles = dict(zip(TYPES, pool.map(stac, TYPES)))
        sicd_job = pool.submit(nitf_xml, bundles["SICD"][0], "SICD")
        sidd_job = pool.submit(nitf_xml, bundles["SIDD"][0], "SIDD")
        references = geographic_points()
        geo_job = pool.submit(geo_support, bundles["GEO"][0], references)
        optics_job = pool.submit(optical_scope)
        sicd, s1 = sicd_job.result()
        support_job = pool.submit(cp_profile, bundles["CPHD"][0], sicd, references)
        sidd, s2 = sidd_job.result()
        receipt = {
            "collect": COLLECT, "official_product_stac": {k: v[1] for k, v in bundles.items()},
            "sicd": {**s1, "collect_start": text(sicd, "Timeline/CollectStart"),
                     "collect_duration_s": float(text(sicd, "Timeline/CollectDuration")),
                     "processed_aperture_relative_s":
                         [float(text(sicd, f"ImageFormation/{field}"))
                          for field in ("TStartProc", "TEndProc")]},
            "sidd": {**s2, "embedded_times":
                         {f: [e.text for e in sidd.iter() if e.tag.endswith("}" + f)]
                          for f in ("CollectionDateTime", "CollectionDuration")}},
            "measured_native": support_job.result(), "measured_geo": geo_job.result(),
            "independent_optics_scope": optics_job.result(),
        }
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()


