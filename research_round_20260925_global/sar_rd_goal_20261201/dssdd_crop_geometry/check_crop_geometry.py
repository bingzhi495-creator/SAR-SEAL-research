"""Verify DSSDD BA1E chip offsets and anonymously read companion scene geometry."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import re
from struct import unpack_from
from urllib.parse import urlsplit
from xml.etree import ElementTree

import numpy as np
from PIL import Image
import requests


REVISION = "b93c0ae86dbfcb7548cc3113a54cf11736c3ed77"
AUTHOR = "https://raw.githubusercontent.com/liyiniiecas/A_Dual-polarimetric_SAR_Ship_Detection_Dataset/" + REVISION
SLC = "S1A_IW_SLC__1SDV_20210326T095453_20210326T095520_037168_046065_BA1E"
GRD = "S1A_IW_GRDH_1SDV_20210326T095454_20210326T095519_037168_046065"
MPC = "https://planetarycomputer.microsoft.com/api"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts"
ASF_XML = f"https://sentinel1-burst.asf.alaska.edu/{SLC}/IW2/VV/3.xml"
TESTS = [
    ("fine_y", ("train", "000399"), ("train", "000401")),
    ("coarse_x", ("train", "000410"), ("train", "000420")),
    ("coarse_x", ("train", "000377"), ("train", "000378")),
    ("coarse_x", ("train", "000374"), ("train", "000378")),
    ("coarse_y", ("train", "000384"), ("train", "000438")),
    ("coarse_y", ("train", "000436"), ("test", "000463")),
    ("coarse_y", ("train", "000420"), ("test", "000460")),
    ("coarse_y", ("train", "000406"), ("train", "000444")),
    ("coarse_y", ("train", "000372"), ("train", "000399")),
    ("negative_wrong_coarse_axis", ("test", "000375"), ("train", "000392")),
]


def request(url, cap, params=None, check_status=True):
    for use_configured_proxy in (True, False, True):
        with requests.Session() as session:
            session.trust_env = use_configured_proxy
            session.auth = lambda request: request
            try:
                with session.get(url, params=params, headers={"Accept-Encoding": "identity"}, timeout=(8, 28),
                                 stream=True, allow_redirects=False) as response:
                    if check_status and response.status_code != 200:
                        raise ValueError(f"Expected HTTP 200, got {response.status_code} from public source {url}")
                    data = response.raw.read(cap + 1, decode_content=True)
                    if len(data) > cap:
                        raise ValueError("Public response exceeded byte cap")
                    redirect = urlsplit(response.headers.get("Location", ""))
                    return data, {"official_source":url, "status":response.status_code,
                                  "response_bytes":len(data), "response_sha256":sha256(data).hexdigest(),
                                  "redirect_host":redirect.hostname}
            except requests.RequestException as exc:
                failure = type(exc).__name__
    raise ConnectionError(f"Public source request failed after bounded retry: {failure}") from None


def author_xml(checkout):
    location = re.compile(re.escape(SLC) + r"_Cal_deb_mat_ML_RGB_(\d+)_(\d+)_(\d+)_(\d+)")
    chips = {}
    for path in sorted((checkout / "annotations").rglob("*.xml")):
        body = path.read_bytes()
        if SLC.encode() not in body:
            continue
        root = ElementTree.fromstring(body)
        matches = location.fullmatch(root.findtext("filename"))
        if not matches or (root.findtext("size/width"),root.findtext("size/height")) != ("256","256"):
            raise ValueError("Unexpected DSSDD chip naming or raster shape")
        key = (path.parent.name, path.stem)
        offsets = tuple(map(int, matches.groups()))
        if chips.setdefault(key, offsets) != offsets:
            raise ValueError("Horizontal and rotated XML crop offsets disagree")
    if len(chips) != 138:
        raise ValueError("Incomplete DSSDD BA1E annotation checkout")
    return chips


def read_author_png(key):
    split, name = key
    raw, receipt = request(f"{AUTHOR}/PNGImages/{split}/{name}.png", 200_000)
    with Image.open(BytesIO(raw)) as image:
        array = np.array(image)
    if array.shape != (256,256,3) or array.dtype != np.uint8:
        raise ValueError("Unexpected shape or type of published PNG")
    return key, (array, receipt)


def compare(first, second, dx, dy):
    width, height = 256 - abs(dx), 256 - abs(dy)
    ax, ay, bx, by = max(0,dx), max(0,dy), max(0,-dx), max(0,-dy)
    a = first[ay:ay+height, ax:ax+width]
    b = second[by:by+height, bx:bx+width]
    if np.array_equal(a, b) and np.any(a.min(axis=(0,1)) != a.max(axis=(0,1))):
        return {"offset_in_pixels":[dx,dy], "shared_width_height_pixels":[width,height],
                "matching_rgb_pixels":width*height, "verified_identical_nonconstant_rgb_strip":True}


def verify_offsets(chips):
    keys = set(k for _,left,right in TESTS for k in (left,right))
    with ThreadPoolExecutor(max_workers=7) as pool:
        images = dict(pool.map(read_author_png, sorted(keys)))
    rows = []
    for case,left,right in TESTS:
        if case == "fine_y":
            candidates = [(0,192)]
        elif case == "coarse_y":
            candidates = product(range(-6,7),range(120,247))
        else:
            candidates = product(range(120,247),range(-12,13))
        matched = [result for dx,dy in candidates
                   if (result := compare(images[left][0],images[right][0],dx,dy))]
        if len(matched) != int(not case.startswith("negative")):
            raise ValueError("Expected a unique positive shift or no shift for the negative control")
        row = {"case":case,"publisher_chip_ids":[list(left),list(right)],"matches":matched}
        if matched:
            x,y = matched[0]["offset_in_pixels"]
            r1,c1,u1,v1 = chips[left]
            r2,c2,u2,v2 = chips[right]
            if c1!=c2:
                row["coarse_step_x"] = (x - (u2-u1)) // (c2-c1)
            elif r1!=r2:
                row["coarse_step_y"] = (y - (v2-v1)) // (r2-r1)
        rows.append(row)
    assert set(row["coarse_step_x"] for row in rows if "coarse_step_x" in row) == {1703}
    assert set(row["coarse_step_y"] for row in rows if "coarse_step_y" in row) == {1311}
    return {"paired_author_scene_chips":len(chips),
            "coarse_block_count":len({(r,c) for r,c,_,_ in chips.values()}),
            "publisher_revision":REVISION,"png_files_read_in_memory":len(images),
            "png_bytes_read_in_memory":sum(receipt["response_bytes"] for _,receipt in images.values()),
            "observed_pairs":rows,"processed_pixel_origin_calibrated":False,
            "relative_author_raster_xy":["1703 * coarse_column + local_x","1311 * coarse_row + local_y"]}


def public_geometry():
    burst_filter = (f"ParentProductName eq '{SLC}.SAFE' and ContentDate/Start ge 2021-03-26T09:54:48Z"
                    " and ContentDate/Start le 2021-03-26T09:55:29Z and PolarisationChannels eq 'VV'")
    item = f"{GRD}_rtc"
    sources = {
        "CDSE_bursts":(CDSE, 85_000, {"$filter":burst_filter,"$top":40},True),
        "ASF_SLC_metadata":(ASF_XML, 1024, None,False),
        "MPC_GRD":(f"{MPC}/stac/v1/collections/sentinel-1-grd/items/{GRD}", 25_000,None,True),
        "MPC_RTC":(f"{MPC}/stac/v1/collections/sentinel-1-rtc/items/{item}", 25_000,None,True),
        "MPC_RTC_TIFF":(f"{MPC}/data/v1/item/bbox/120.8,31.0,120.9,31.1/256x256.tif", 650_000,
                         {"collection":"sentinel-1-rtc","item":item,"assets":"vv"},True),
    }
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = dict(zip(sources,pool.map(lambda p:request(*p[:3],check_status=p[3]),sources.values())))
    all_bursts = json.loads(results["CDSE_bursts"][0])
    bursts = all_bursts["value"]
    if "@OData.nextLink" in all_bursts or len(bursts)!=27 or not all(b["ParentProductName"]==SLC+".SAFE" and b["GeoFootprint"] for b in bursts):
        raise ValueError("CDSE burst catalogue incomplete or mismatched")
    results["CDSE_bursts"][1].update(burst_count=len(bursts), subswath_counts=dict(Counter(b["SwathIdentifier"] for b in bursts)),
                                     query_filter=burst_filter, exact_parent_all=True,
                                     reported_samples_per_burst_by_subswath={b["SwathIdentifier"]:b["SamplesPerBurst"] for b in bursts})
    for key in ("MPC_GRD","MPC_RTC"):
        content, receipt = results[key]
        metadata = json.loads(content)
        if metadata["properties"]["sat:absolute_orbit"]!=37168 or "_046065" not in metadata["id"]:
            raise ValueError("MPC STAC source orbit or data take differs")
        receipt.update(item=metadata["id"], absolute_orbit=37168, datatake="046065")
        if key=="MPC_RTC":
            receipt["asset_epsg"]=metadata["properties"]["proj:epsg"]
    data, receipt = results["MPC_RTC_TIFF"]
    if data[:4] != b"II*\x00":
        raise ValueError("MPC sample is not a little-endian classic TIFF")
    ifd = unpack_from("<I",data,4)[0]
    count = unpack_from("<H",data,ifd)[0]
    tags = {}
    for index in range(count):
        tag, kind, _, value = unpack_from("<HHII",data,ifd+2+12*index)
        tags[tag] = value if kind==4 else value & 65535
    contains_geotiff_tags = [tag for tag in (33550,33922,34735) if tag in tags]
    if (tags.get(256),tags.get(257))!=(256,256) or len(contains_geotiff_tags)!=3:
        raise ValueError("MPC sample lacks required GeoTIFF checks")
    receipt.update(geometry_tag_ids=contains_geotiff_tags, raster_shape=[256,256],collection="sentinel-1-rtc",
                   stac_item=item,published_raw=False)
    return {key:receipt for key,(_,receipt) in results.items()}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("publisher_sparse_checkout",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    with ThreadPoolExecutor(max_workers=2) as pool:
        crop_proof = pool.submit(verify_offsets,author_xml(args.publisher_sparse_checkout))
        geometry_proof = pool.submit(public_geometry)
        receipt = {"parent_scene":SLC,"author_registration":crop_proof.result(),"official_geometry":geometry_proof.result(),
                   "geographic_crop_tiepoints_verified":0,"raw_bytes_read":0,"formal_sea_area_km2_added":0,"score_status":"not_run"}
    args.output.write_text(json.dumps(receipt,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")
