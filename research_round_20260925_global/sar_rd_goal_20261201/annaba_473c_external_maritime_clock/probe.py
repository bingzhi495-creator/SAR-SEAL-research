"""Screen small independent civil metadata sources for same-time evidence at Annaba 473C."""
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from urllib.parse import quote

import requests
from shapely.geometry import Point, shape


HERE = Path(__file__).resolve().parent
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
PARENT = "S1B_IW_RAW__0SDV_20200628T172813_20200628T172846_022237_02A342_473C.SAFE"
UTC = timezone.utc
DAY = "2020-06-28"
WIKI = "https://commons.wikimedia.org/w/api.php"
TITLES = ("File:Le coucher du soleil sur la plage de chapuis à Annaba.jpg", "File:Plage Oued el gueb à Annaba.jpg")
IMF = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/"
GDP = "https://erddap.aoml.noaa.gov/gdp/erddap/tabledap/drifter_hourly_qc.csv"
OSMC = "https://osmc.noaa.gov/erddap/tabledap/OSMC_flattened.csv"
IOC = "https://www.ioc-sealevelmonitoring.org/service.php"
PSMSL = "https://psmsl.org/data/obtaining/"


def provider(url, cap, params=None, prefer_proxy=False):
    for use_proxy in ((True, False) if prefer_proxy else (False, True)):
        try:
            with requests.Session() as session:
                session.trust_env = use_proxy
                with session.get(url, params=params, stream=True, auth=lambda request: request,
                                 timeout=(7, 20), headers={"Accept-Encoding": "identity", "User-Agent":
                                     "SAR public civil metadata verification (read-only)"}) as response:
                    body = response.raw.read(cap + 1, decode_content=True)
                    if len(body) > cap:
                        raise ValueError(f"Bounded anonymous response exceeded cap for {url}")
                    return body, dict(url=response.url, http=response.status_code, bytes=len(body),
                                      sha256=sha256(body).hexdigest())
        except requests.exceptions.RequestException:
            continue
    return b"", dict(url=requests.Request("GET", url, params=params).prepare().url, http=None, bytes=0, sha256=None)


def json_required(url, cap, params=None, prefer_proxy=False):
    data, evidence = provider(url, cap, params, prefer_proxy)
    if evidence["http"] != 200:
        raise ValueError(f"Public JSON could not be retrieved for {url}: {evidence['http']}")
    return json.loads(data), evidence


def iso(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(UTC)


def parent():
    params = {"$filter": f"Name eq '{PARENT}'", "$select": "Name,ContentDate,GeoFootprint", "$top": 2}
    response, evidence = json_required(CDSE, 25_000, params)
    raw, = response["value"]
    if raw["Name"] != PARENT:
        raise ValueError("Wrong public satellite parent")
    polygon = shape(raw["GeoFootprint"])
    start, stop = (iso(raw["ContentDate"][key]) for key in ("Start", "End"))
    return polygon, start, stop, dict(date=raw["ContentDate"], bounds_wgs84=polygon.bounds, evidence=evidence)


def coast_photos():
    json_data, evidence = json_required(WIKI, 35_000, {
        "action": "query", "prop": "imageinfo", "titles": "|".join(TITLES),
        "iiprop": "timestamp|metadata", "format": "json", "formatversion": 2,
    }, prefer_proxy=True)
    selected = []
    for item in json_data["query"]["pages"]:
        image, = item["imageinfo"]
        utc_stamp = image["timestamp"]
        fields = {field["name"]: field["value"] for field in image["metadata"]}
        camera = datetime.strptime(fields["DateTimeOriginal"], "%Y:%m:%d %H:%M:%S")
        gps = fields.get("GPSDateStamp")
        gps_raw = fields.get("GPSTimeStamp")
        gps_time = None
        if gps and gps_raw:
            h, m, s = [Fraction(text) for text in re.findall(r"\d+/\d+", gps_raw)]
            start = datetime.strptime(gps, "%Y:%m:%d").replace(tzinfo=UTC)
            gps_time = (start + timedelta(seconds=float(3600*h + 60*m + s))).isoformat()
        selected.append(dict(title=item["title"], upload_utc=utc_stamp, original_clock=camera.isoformat(), gps_utc=gps_time,
                             original_camera_date_matches_scene=camera.date().isoformat() == DAY))
    if {item["title"] for item in selected} != set(TITLES):
        raise ValueError("Expected both independent coast photo metadata entries")
    return dict(evidence=evidence, records=sorted(selected, key=lambda x: x["title"]), photographs_read=0)


def port_activity():
    route = IMF + "PortWatch_ports_database/FeatureServer/0/query"
    q = {"f": "json", "where": "LOCODE = 'DZ AAE'", "outFields": "portid,portname,ISO3,LOCODE",
         "returnGeometry": "false", "resultRecordCount": 3}
    response, index = json_required(route, 20_000, q)
    found, = response["features"]
    coord = found["attributes"]
    coord["LOCODE"] = coord["LOCODE"].replace(" ", "")
    if coord != {"portid": "port53", "portname": "Annaba", "ISO3": "DZA", "LOCODE": "DZAAE"}:
        raise ValueError(f"Unexpected IMF port registry identity: {coord}")
    q = {"f": "json", "where": "portid = 'port53' AND date >= DATE '2020-06-27' AND date < DATE '2020-06-30'",
         "outFields": "date,portcalls,portcalls_dry_bulk,portcalls_general_cargo,portcalls_roro,portcalls_container,portcalls_tanker",
         "returnGeometry": "false", "resultRecordCount": 5, "orderByFields": "date"}
    result, values = json_required(IMF + "Daily_Ports_Data/FeatureServer/0/query", 30_000, q)
    if result.get("exceededTransferLimit"):
        raise ValueError("Public PortWatch date interval is incomplete")
    records = [item["attributes"] for item in result["features"]]
    if len(records) != 3 or not any(row["date"] == DAY for row in records):
        raise ValueError("Public PortWatch dates failed to cover scope")
    return dict(site=coord, records=records, index=index, evidence=values, temporal_resolution="calendar_day",
                includes_per_vessel_time_or_identity=False)


def erddap(url, start, stop, bounds, fields="time,latitude,longitude"):
    x0, y0, x1, y1 = bounds
    fmt = lambda time: time.isoformat().replace("+00:00", "Z")
    q = (f"{fields}&time>={fmt(start)}&time<={fmt(stop)}"
         f"&longitude>={x0}&longitude<={x1}&latitude>={y0}&latitude<={y1}")
    data, evidence = provider(url + "?" + quote(q, safe=",&=:-"), 80_000)
    if evidence["http"] == 200 and data.startswith(b"time,latitude,longitude"):
        parsed = list(csv.DictReader(StringIO(data.decode("utf-8"))))[1:]
        return parsed, dict(state="verified_data_rows", count=len(parsed), evidence=evidence)
    if evidence["http"] == 404 and b"nRows = 0" in data:
        return [], dict(state="verified_no_rows", count=0, evidence=evidence)
    return [], dict(state="access_failed_or_unrecognized", count=None, evidence=evidence)


def water_platforms(poly, start, stop):
    zero = start.replace(hour=0, minute=0, second=0, microsecond=0)
    last = zero + timedelta(days=1) - timedelta(seconds=1)
    broad = (0, 34, 16, 42)
    queries = {"drifter_parent_day": (GDP, zero, last, poly.bounds),
               "drifter_regional_positive_control": (GDP, zero, last, broad),
               "osmc_expanded_parent": (OSMC, start - timedelta(seconds=180), stop + timedelta(seconds=180), poly.bounds)}
    result = {}
    for label, (url, begin, end, bbox) in queries.items():
        rows, status = erddap(url, begin, end, bbox)
        status.update(bounds=bbox, start_utc=begin.isoformat(), stop_utc=end.isoformat())
        if status["count"] is not None:
            status["within_sar_polygon"] = sum(poly.covers(Point(float(row["longitude"]), float(row["latitude"]))) for row in rows)
        result[label] = status
    return result


def geom_area(lonlat):
    x, y = lonlat
    return -2 <= x <= 9 and 34.8 <= y <= 37.3


def sea_level_archives():
    stations, evidence = json_required(IOC, 2_500_000, {"query": "stationlist", "format": "json"})
    area_iso = {"ALG", "DZA", "DZ"}
    names = {"ANNABA", "BONE", "BÔNE"}
    list_count = len(stations)
    matches = [item for item in stations if item.get("country", "").upper() in area_iso or item["Location"].upper() in names]
    outcome = {"ioc_station_list_count": list_count, "ioc_algeria_or_annaba_count": len(matches), "ioc_evidence": evidence}
    for product in ("rlr", "met"):
        raw, receipt = provider(PSMSL + f"{product}.monthly.data/filelist.txt", 350_000)
        if receipt["http"] != 200 or b";" not in raw:
            outcome[product] = dict(read_status="unavailable", evidence=receipt)
            continue
        rows = [line.split(";") for line in raw.decode("utf-8", errors="replace").splitlines() if line.strip()]
        regional = [row[3].strip() for row in rows if geom_area((float(row[2]), float(row[1])))]
        outcome[product] = dict(stations=len(rows), annaba_name_matches=sum(row[3].strip().upper() in names for row in rows),
                                within_regional_box=len(regional), evidence=receipt)
    return outcome


def main():
    poly, start, stop, metadata = parent()
    with ThreadPoolExecutor(max_workers=4) as workers:
        photo_job = workers.submit(coast_photos)
        ports_job = workers.submit(port_activity)
        platform_job = workers.submit(water_platforms, poly, start, stop)
        tides_job = workers.submit(sea_level_archives)
        surveys = dict(coastal_photos=photo_job.result(), daily_port_calls=ports_job.result(),
                       water_platforms=platform_job.result(), open_tide_catalogues=tides_job.result())
    return dict(parent=PARENT, footprint=metadata, sources=surveys,
                qualifying_moving_vessel_references=0, qualifying_empty_water_coverage_km2=None,
                newly_scoreable_scenes=0, photo_bytes_read=0, waveform_bytes_read=0)


if __name__ == "__main__":
    evidence = main()
    (HERE / "receipt.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print({key: (value["state"], value["count"]) for key, value in evidence["sources"]["water_platforms"].items()})
    print(evidence["sources"]["daily_port_calls"]["records"])
    print(evidence["sources"]["coastal_photos"]["records"])
