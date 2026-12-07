"""Join planned IW datatakes to exact issued RAW catalogue entries at two port points."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import requests
from shapely import wkt
from shapely.geometry import Point, Polygon, shape, box

HERE = Path(__file__).resolve().parent
PLAN_ROOT = "https://sentinels.copernicus.eu/documents/d/sentinel/"
KML = ("s1c_mp_user_20261204t174625_20261226t201300", "s1d_mp_user_20261204t180029_20261224t194200")
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
POINTS = (Point(12.28517,44.49581), Point(12.306,44.4948))
PORT_BOX = box(12.28,44.47,12.31,44.51)


def payload(response, maximum):
    response.raise_for_status()
    data = response.raw.read(maximum + 1)
    if len(data) > maximum:
        raise ValueError("Bounded public response larger than expected")
    return data, {"url": response.url, "http": response.status_code, "bytes": len(data),
                  "sha256": sha256(data).hexdigest()}


def read_plan(suffix):
    with requests.get(PLAN_ROOT+suffix, timeout=25, stream=True) as reply:
        data, record = payload(reply, 5_000_000)
    placemarks = ET.fromstring(data).findall(".//{*}Placemark")
    found = []
    for item in placemarks:
        values = {n.attrib["name"]:n.findtext("{*}value") for n in item.findall("./{*}ExtendedData/{*}Data")}
        if values.get("Mode") != "IW":
            continue
        start,end = (values[key] for key in ("ObservationTimeStart","ObservationTimeStop"))
        if end <= "2026-12-05T00:00:00" or start >= "2026-12-25T00:00:00":
            continue
        matches = [False,False]
        for ring in item.findall(".//{*}coordinates"):
            points = [tuple(map(float,token.split(",")[:2])) for token in ring.text.split()]
            if not points:
                continue
            xs,ys = zip(*points)
            if not box(min(xs),min(ys),max(xs),max(ys)).intersects(PORT_BOX):
                continue
            poly = Polygon(points)
            if poly.is_valid:
                matches = [flag or poly.covers(p) for flag,p in zip(matches,POINTS)]
        if any(matches):
            found.append({"datatake": values["DatatakeId"].zfill(6), "platform": values["SatelliteId"],
                          "absolute_orbit": int(values["OrbitAbsolute"]), "polarization": values["Polarisation"],
                          "start_utc": start+"Z", "end_utc":end+"Z", "named_points_in_planned_ring":matches})
    return {"source":record,"plan_segments":len(placemarks),"port_iw_segments":found}


def catalogue(platform, take):
    locus = "OData.CSC.Intersects(area=geography'SRID=4326;POINT(12.28517 44.49581)')"
    params = {"$filter":f"Collection/Name eq 'SENTINEL-1' and startswith(Name,'{platform}_IW_RAW') and contains(Name,'{take}') and {locus}",
              "$select":"Id,Name,ContentDate,GeoFootprint","$top":10}
    with requests.get(CDSE,params=params,timeout=25,stream=True) as page:
        data, record = payload(page, 24_000)
    package = json.loads(data)
    if "@odata.nextLink" in package:
        raise ValueError("Scope requires complete catalogue pagination")
    rows = []
    for row in package["value"]:
        name = row["Name"]
        if not name.startswith(platform+"_IW_RAW") or name.split("_")[-2] != take:
            raise ValueError("Returned RAW does not match spacecraft and take")
        bounds = shape(row["GeoFootprint"]) if isinstance(row["GeoFootprint"],dict) else wkt.loads(row["GeoFootprint"])
        rows.append({"raw_product":name,"id":row["Id"],"official_time":row["ContentDate"],
                     "named_points_in_raw_footprint":[bounds.covers(p) for p in POINTS]})
    return {"source":record,"rows":rows}


def run():
    with ThreadPoolExecutor(4) as pool:
        downloads = [pool.submit(read_plan,s) for s in KML]
        outputs = [pool.submit(catalogue,"S1C",take) for take in ("015480","015641")]
        plans = [f.result() for f in downloads]
        products = [f.result() for f in outputs]
    segments = sorted((p for plan in plans for p in plan["port_iw_segments"]),key=lambda row:row["start_utc"])
    assert all(p["polarization"] == "DV" for p in segments)
    return {"plans":plans,"time_sorted_port_segments":segments,
            "issued_015480_and_future_015641":products,
            "positive_reference_receipt_sha256":sha256((HERE.parent/"italy_mnsw_public_actual_port_call"/"receipt.json").read_bytes()).hexdigest(),
            "checked_target_dates_are_covered_by_documented_observations":False,
            "new_ordinary_waveform_bytes":0,"new_independent_ship_truth":0,"formal_scored_water_km2":0}


if __name__ == "__main__":
    print(json.dumps(run(),indent=2,sort_keys=True))
