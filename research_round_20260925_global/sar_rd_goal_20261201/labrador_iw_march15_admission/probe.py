"""Bounded anonymous geospatial and time admission checks for the Labrador IW pass."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
import json
import math
from pathlib import Path
from urllib.parse import quote, urlparse

from bs4 import BeautifulSoup
import requests
from shapely.geometry import Point, Polygon, shape
from shapely.ops import transform, unary_union

HERE = Path(__file__).resolve().parent
DEFAULT_OCEAN = HERE.parents[1] / "independent_pass_inventory/catalog_cache/ocean.json"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
RCM = "https://www.eodms-sgdot.nrcan-rncan.gc.ca/search/collections/"
ED = "https://erddap.cioosatlantic.ca/erddap/tabledap/"
AIS = ("https://dbwms-srv1.compusult.com/ServiceDBWMS/webservices/geodb/AIS/ogcapi/collections/ships")
HF = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
RAW = "S1A_IW_RAW__0SDV_20250315T214840_20250315T214912_058321_0735B4_4BEE"
ZARR = "s1a-iw-raw-s-vh-20250315t214840-20250315t214912-058321-0735b4.zarr"
FOOTPRINT = ((-62.484, 53.1466), (-61.8431, 51.2055), (-58.3222, 51.5017), (-58.8045, 53.4501))
BBOX = "-62.49,51.20,-58.32,53.46"
ACQ = ("2025-03-15T21:48:40.472Z", "2025-03-15T21:49:12.871Z")
DNB = ("VNP03DNB", "VJ103DNB", "VJ203DNB")
CTD = ("nafc_multispecies_ctd_profiles", "nafc_azmp_ctd_profiles",
       "nafc_station_27_ctd_profiles", "nafc_nsrf_ctd_profiles")
ICE_PDF = "https://www.gov.nl.ca/eccc/files/2025-03-18-19_All-Ice_Thickness_Measurements.pdf"
ICE_FIELD = (("N6", -60.496240, 53.266430, .97), ("N7", -60.189179, 53.338523, 1.30),
             ("N8", -60.083033, 53.393533, .97), ("N9", -59.970317, 53.547369, 1.20))


def widened(seconds):
    start, end = (datetime.fromisoformat(t.replace("Z", "+00:00")) for t in ACQ)
    d = timedelta(seconds=seconds)
    return tuple(t.isoformat().replace("+00:00", "Z") for t in (start-d, end+d))


def bounded(url, params=None, cap=110000, proxy=False, headers=None):
    with requests.Session() as client:
        client.trust_env = proxy
        with client.get(url, params=params, stream=True, timeout=(7, 14),
                        auth=lambda req: req, headers=headers) as reply:
            raw = reply.raw.read(cap + 1, decode_content=True)
            assert len(raw) <= cap
            return raw, dict(status=reply.status_code, bytes=len(raw), sha256=sha256(raw).hexdigest(),
                             origin=urlparse(reply.url).hostname, content_range=reply.headers.get("Content-Range"))


def cmr(params, cap=250000):
    blob, digest = bounded(CMR, params, cap)
    assert digest["status"] == 200
    return json.loads(blob)["feed"]["entry"], digest


def catalog():
    parents, parent_receipt = cmr(dict(provider="ASF", producer_granule_id=RAW))
    p, = [r for r in parents if r["title"] == RAW+"-RAW"]
    assert p["id"] == "G3450734480-ASF" and (p["time_start"], p["time_end"]) == ACQ
    ring = list(map(float, p["polygons"][0][0].split()))
    pts = list(zip(ring[1::2], ring[::2]))
    assert Polygon(pts).equals(Polygon(FOOTPRINT))
    all_bursts, burst_receipt = cmr(dict(collection_concept_id="C2709161906-ASF", temporal=",".join(ACQ),
                                       bounding_box=BBOX, page_size=120))
    return dict(raw_id=p["id"], start_end_utc=ACQ, raw_receipt=parent_receipt,
                nominal_outline=FOOTPRINT, catalog_burst_access=burst_receipt,
                encountered_burst_records=len(all_bursts), focused_product_suffix_2A55_records=
                sum("_2A55-BURST" in r.get("title","") for r in all_bursts))


def viirs(short_name):
    got, rest = cmr(dict(short_name=short_name, bounding_box=BBOX, temporal=",".join(widened(60)), page_size=15))
    rest.update(records=len(got), collection=short_name)
    return rest


def regional_points(which):
    if which == "collection":
        url, params = AIS, {"f": "json"}
    else:
        url, params = AIS + "/items", {"f": "json", "limit": 1}
        if which.startswith("box"):
            params["bbox"] = BBOX
        if which.endswith("exact"):
            params["datetime"] = "/".join(widened(60))
    raw, digest = bounded(url, params)
    assert digest["status"] == 200
    d = json.loads(raw)
    if which == "collection":
        digest["advertised_temporal_extent"] = d["extent"]["temporal"]["interval"]
    else:
        digest.update(number_matched=d["numberMatched"], counts_printed_only=True)
        if d["numberReturned"]:
            digest["control_observation_timestamp"] = d["features"][0]["properties"]["Observation_Time"]
    return digest


def space_agency(collection, whole_day):
    calendar_day = "2025-03-15T00:00:00Z/2025-03-16T00:00:00Z"
    raw, digest = bounded(RCM + collection + "/items",
        dict(bbox=BBOX, datetime=calendar_day if whole_day else "/".join(widened(60)), limit=20), 200000)
    assert digest["status"] == 200
    d = json.loads(raw)
    assert d["type"] == "FeatureCollection" and not any(l.get("rel") == "next" for l in d.get("links", []))
    digest.update(features_returned=len(d["features"]), collection=collection)
    return digest


def cioos(name):
    t0,t1 = widened(60)
    q = (f"time,longitude,latitude&time>={t0}&time<={t1}"
         "&longitude>=-62.49&longitude<=-58.32&latitude>=51.20&latitude<=53.46")
    raw, digest = bounded(ED + name + ".csv?" + quote(q, safe=",&"), cap=120000)
    if digest["status"] == 404:
        assert b"no matching results" in raw
        digest["qualifying_rows"] = 0
    else:
        assert digest["status"] == 200
        digest["qualifying_rows"] = len(raw.splitlines()) - 2
    return digest


def open_echo_metadata():
    url = f"{HF}{ZARR}/burst_0/echo/zarr.json"
    raw, receipt = bounded(url, cap=4096, proxy=True)
    assert receipt["status"] == 200
    echo = json.loads(raw)
    assert echo["zarr_format"] == 3 and echo["data_type"] == "complex64"
    receipt.update(shape=echo["shape"], dtype=echo["data_type"], waveform_bytes=0, public_url=url)
    return receipt


def night_lights():
    url = ("https://eogdata.mines.edu/wwwdata/viirs_products/vbd-pub/v23/can/fnl/"
           "VBD_npp_d20250315_can_noaa_ops_v23.csv")
    raw, digest = bounded(url, cap=150000, headers={"Range": "bytes=0-65535"})
    soup = BeautifulSoup(raw, "html.parser")
    digest["anonymous_received_sign_in_form"] = bool(soup.find("input", type="password"))
    digest["retrieved_night_light_detections"] = 0 if digest["anonymous_received_sign_in_form"] else None
    return digest


def mapped_geometry(filename):
    p = Polygon(FOOTPRINT)
    source = filename.read_bytes()
    ocean = unary_union([shape(x["geometry"]).intersection(p) for x in json.loads(source)["features"]])
    yscale = 111132.954
    xscale = 111319.491 * math.cos(math.radians(p.centroid.y))
    plane = lambda x, y: (x * xscale, y * yscale)
    boundary = transform(plane, p)
    ice = {}
    for name, x,y, thickness in ICE_FIELD:
        point = Point(x,y)
        ice[name] = dict(inside_nominal_parent=p.covers(point), distance_to_parent_m=boundary.distance(transform(plane,point)),
                         thickness_m=thickness)
    return dict(land_and_water_parent_km2=boundary.area / 1e6,
                approximate_natural_earth_mapped_ocean_km2=transform(plane,ocean).area/1e6,
                water_map_bbox_wsen=ocean.bounds, water_map_sha256=sha256(source).hexdigest(),
                ice_report_url=ICE_PDF, sampled_three_to_four_days_after_acquisition=ice)


def capture(future):
    try:
        return future.result()
    except (AssertionError, OSError, ValueError, requests.RequestException) as failure:
        return dict(error=type(failure).__name__)


def run(ocean):
    with ThreadPoolExecutor(8) as p:
        extent = p.submit(mapped_geometry, ocean)
        jobs = {"catalog":p.submit(catalog), "open_echo_metadata":p.submit(open_echo_metadata),
                "night_lights":p.submit(night_lights)}
        jobs.update({f"viirs_{name}":p.submit(viirs, name) for name in DNB})
        jobs.update({f"cioos_{name}":p.submit(cioos, name) for name in CTD})
        jobs.update({f"compusult_{name}":p.submit(regional_points, name)
                     for name in ("collection", "global_live", "global_exact", "box_exact", "box_live")})
        jobs.update({f"eodms_{name}_{period}":p.submit(space_agency, name, period=="day")
                     for name in ("RCMImageProducts","rcm-ard") for period in ("exact","day")})
        report = {name:capture(future) for name, future in jobs.items()}
        report["geometry"] = extent.result()
    report.update(independent_point_references_qualified=0, point_reference_coverage_complete=False,
                  transmitted_waveform_bytes=0, individual_tracks_saved=0, engineering_scored=False)
    assert report["catalog"]["raw_id"] == "G3450734480-ASF"
    with (HERE / "labrador_receipt.json").open("x", encoding="utf-8") as file:
        json.dump(report,file, indent=2,sort_keys=True, allow_nan=False)
        file.write("\n")
    print(json.dumps(report, sort_keys=True),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ocean", default=DEFAULT_OCEAN, type=Path)
    run(parser.parse_args().ocean)

