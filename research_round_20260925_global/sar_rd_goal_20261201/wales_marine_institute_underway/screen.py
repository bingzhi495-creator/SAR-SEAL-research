"""Screen Irish research-vessel GPS coverage after the 82C1 blind lock."""
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

from pyproj import Geod
import requests


API = "https://erddap.marine.ie/erddap/tabledap/imipublicunderway.csv"
REGION = (-6.58, 51.85, -5.15, 52.54)
START = datetime.fromisoformat("2020-12-03T18:06:16+00:00")
END = datetime.fromisoformat("2020-12-03T18:06:48+00:00")
COLS = "time,longitude,latitude,platform_name"
REGION_QUERY = "&longitude>=-6.58&longitude<=-5.15&latitude>=51.85&latitude<=52.54"
QUERIES = {
    "wide_target_day": COLS + "&time>=2020-12-03T00:00:00Z&time<2020-12-04T00:00:00Z",
    "wide_near_time": COLS + "&time>=2020-12-03T18:01:16Z&time<=2020-12-03T18:11:48Z",
    "both_bursts_bounding_box_december": COLS + "&time>=2020-12-01T00:00:00Z&time<2021-01-01T00:00:00Z" + REGION_QUERY,
    "region_same_year_positive_control": COLS +
        "&time>=2020-01-01T00:00:00Z&time<2021-01-01T00:00:00Z" + REGION_QUERY + '&orderByLimit("5")',
}
GEOD = Geod(ellps="WGS84")


def fetch(query):
    with requests.get(API + "?" + query, stream=True, timeout=(12,40)) as response:
        data = bytearray()
        for chunk in response.iter_content(4096):
            data.extend(chunk)
            if len(data) > 300_000:
                raise ValueError("Response exceeded the bounded read")
        status, url = response.status_code, response.url
    body = data.decode("utf-8")
    if status == 404 and "nRows = 0" in body:
        rows = []
    elif status == 200:
        parsed = list(csv.DictReader(body.splitlines()))
        if not parsed or parsed[0]["time"] != "UTC":
            raise ValueError("Unrecognizable measurement units")
        rows = parsed[1:]
    else:
        raise ValueError("ERDDAP did not return CSV or a verified zero-row response")
    receipt = dict(http=status,url=url,bytes=len(data),sha256=sha256(data).hexdigest(),
                   matched_rows=len(rows),declared_no_rows=status==404)
    return receipt, rows


def study():
    with ThreadPoolExecutor(max_workers=4) as pool:
        entries = dict(zip(QUERIES,pool.map(fetch,QUERIES.values()),strict=True))
    near = entries["wide_near_time"][1]
    lon0,lat0,lon1,lat1 = REGION
    distances, exact_count = [],0
    for row in near:
        lon,lat = float(row["longitude"]),float(row["latitude"])
        clip = min(max(lon,lon0),lon1), min(max(lat,lat0),lat1)
        distances.append(GEOD.inv(lon,lat,*clip)[2]/1000)
        time = datetime.fromisoformat(row["time"].replace("Z","+00:00"))
        exact_count += int(START <= time <= END)
    valid_control = entries["region_same_year_positive_control"][1]
    if not valid_control or any(not (lon0<=float(x["longitude"])<=lon1 and lat0<=float(x["latitude"])<=lat1)
                                for x in valid_control):
        raise ValueError("Regional geographic positive control did not pass")
    if entries["both_bursts_bounding_box_december"][1]:
        raise ValueError("December regional data now requires a direct chronological pairing")
    return dict(source_metadata="https://erddap.marine.ie/erddap/info/imipublicunderway/index.html",
                parent="S1A_IW_RAW__0SDV_20201203T180616_20201203T180648_035525_04274E_82C1.SAFE",
                region_wgs84=list(REGION), receipts={k:v[0] for k,v in entries.items()},
                positive_control_first_utc=valid_control[0]["time"],
                nearest_report_to_clipped_bounding_box_km=round(min(distances),3),
                exact_parent_time_global_rows=exact_count,
                global_day_distinct_vessels=len({r["platform_name"] for r in entries["wide_target_day"][1]}),
                saved_ship_positions=False,precision=None,recall=None,false_alarm_density=None)


if __name__=="__main__":
    result = study()
    text = json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n"
    path = Path(__file__).resolve().parent/"results.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8"))!=result:
        raise ValueError("Re-query differs from the saved application responses")
    path.write_text(text,encoding="utf-8")
    print(text)

