"""Bounded public cross-check of the D3C7 pass west of Ireland and independent observations."""
import csv
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests
import zstandard
from shapely.geometry import Point, Polygon

DAY = "2024-07-13"
RAW = "S1A_IW_RAW__0SDV_20240713T182326_20240713T182358_054746_06AA71_D3C7"
PRODUCT = "s1a-iw-raw-s-vh-20240713t182326-20240713t182358-054746-06aa71.zarr"
HF = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/" + PRODUCT + "/"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
ICE = "https://ocean.ices.dk/api/Download/"
MI = "https://erddap.marine.ie/erddap/tabledap/imipublicunderway.csv"
M5 = "oy-observation-network-imdbon-deployment-of-weather-buoy-at-m5-celtic-sea-from-july-2024-august-2026"
START = datetime.fromisoformat(DAY + "T18:23:26+00:00")
END = datetime.fromisoformat(DAY + "T18:23:58+00:00")


class PublicSession(requests.Session):
    def __init__(self):
        super().__init__()
        self.auth = lambda req: req

    def rebuild_auth(self, req, response):
        req.headers.pop("Authorization", None)


def fetch(url, limit, *, params=None, body=None, span=None, direct=False, accepted_errors=()):
    with PublicSession() as session:
        if direct:
            session.trust_env = False
        headers = {"Accept-Encoding": "identity"}
        if span:
            headers["Range"] = f"bytes={span[0]}-{span[1]}"
        with session.request("GET" if body is None else "POST", url, params=params, json=body,
                             headers=headers, timeout=(6, 22), stream=True) as response:
            if response.status_code not in accepted_errors:
                response.raise_for_status()
            data = response.raw.read(limit + 1, decode_content=True)
            if len(data) > limit:
                raise ValueError("Byte ceiling exceeded")
            if span and (response.status_code != 206 or len(data) != span[1] - span[0] + 1 or not re.fullmatch(
                    fr"bytes {span[0]}-{span[1]}/\d+", response.headers.get("Content-Range", ""))):
                raise ValueError("Exact HTTP range was not honored")
            return data, {"status": response.status_code, "bytes": len(data)}


def js(url, limit, **args):
    b, info = fetch(url, limit, **args)
    return json.loads(b), info


def radar():
    collection, http = js(CMR, 120_000, params={"provider": "ASF", "producer_granule_id": RAW+"*",
                          "options[producer_granule_id][pattern]": "true", "page_size": 15})
    rows = collection["feed"]["entry"]
    polys = []
    for r in rows:
        v = np.fromstring(r["polygons"][0][0], sep=" ").reshape(-1, 2)
        polys.append(Polygon(v[:, ::-1]))
    poly = polys[0]
    if any(not g.equals(poly) for g in polys):
        raise ValueError("Product catalogue records disagree")
    h, h_http = fetch(HF + "burst_0/zarr.json?instrument_prefix=8192", 8192, span=(0, 8191))
    text = h.decode("ascii")
    i = text.index("{", text.index("[", text.index('"metadata"')))
    p, _ = json.JSONDecoder().raw_decode(text, i)
    if p["error_flag"] or not p["sync_marker_valid"] or p["signal_type_name"] != "echo":
        raise ValueError("Invalid raw packet")
    z, z_http = js(HF+"burst_0/echo/zarr.json", 4096)
    if z["data_type"] != "complex64" or z["shape"][1] != p["samples_per_line"]:
        raise ValueError("Echo and measured packet disagree")
    size = z["chunk_grid"]["configuration"]["chunk_shape"]
    token, echo_http = fetch(HF+"burst_0/echo/c/0/0", 350_000)
    binary = zstandard.ZstdDecompressor().decompress(token, max_output_size=8*np.prod(size).item())
    blocks = np.frombuffer(binary, dtype="<c8").reshape(size)
    instant = datetime(1980, 1, 6,tzinfo=timezone.utc) + timedelta(seconds=p["coarse_time"]-18,
                                                                  microseconds=p["fine_time"]*1e6)
    return poly, {"product": RAW, "metadata": dict(http, ids=[r["id"] for r in rows]),
                  "nominal_polygon_wgs84": list(poly.exterior.coords),
                  "group_zero": dict(h_http, swath=f"IW{p['swath_number']-9}", packet_utc=instant.isoformat(),
                                     pulse_spacing_s=p["pri"], shape=z["shape"], shape_http=z_http),
                  "waveform": dict(echo_http, shape=size, finite=np.isfinite(blocks).sum().item(),
                                   nonzero=np.count_nonzero(blocks), persisted_samples=0)}


def underway(poly):
    q = "?time,latitude,longitude,ices_platform_code,cruise&time%3E=2024-07-13T18:19:00Z&time%3C=2024-07-13T18:29:00Z"
    payload, status = fetch(MI+q, 8096)
    rows = list(csv.DictReader(io.StringIO(payload.decode())))[1:]
    basis = [datetime.fromisoformat(r["time"].replace("Z","+00:00")) for r in rows]
    return dict(status, reported_rows=len(rows), reported_platforms=len({r["ices_platform_code"] for r in rows}),
                rows_inside_raw_polygon=sum(poly.covers(Point(float(r["longitude"]),float(r["latitude"]))) for r in rows),
                row_times_utc=[x.isoformat() for x in basis],
                within_parent_time=sum(START <= x <= END for x in basis),
                minimum_gap_from_parent_s=min(max(0,(START-x).total_seconds(),(x-END).total_seconds()) for x in basis))


def buoy(poly):
    a, transport = js("https://data.gov.ie/api/3/action/package_show", 90_000, params={"id": M5})
    row=a["result"]
    point=Point(-6-42.142/60,51+41.394/60)
    return dict(transport, deployment_public_date=DAY, published_site_inside_raw_polygon=poly.covers(point),
                resources=len(row["resources"]), website_resources=sum("marine.ie" in r["url"] for r in row["resources"]))


def optical(poly):
    w,s,e,n=poly.bounds
    coords=f"{w} {s},{e} {s},{e} {n},{w} {n},{w} {s}"
    day=f"ContentDate/Start gt {DAY}T00:00:00.000Z and ContentDate/Start lt 2024-07-14T00:00:00.000Z"
    a, ah=js("https://catalogue.dataspace.copernicus.eu/odata/v1/Products", 100_000, params={"$filter":
        "Collection/Name eq 'SENTINEL-2' and contains(Name,'MSIL2A') and "+day+
        f" and OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({coords}))')",
        "$select":"Name,Id,ContentDate,GeoFootprint", "$top":100})
    b, bh=js("https://earth-search.aws.element84.com/v1/search", 140_000, params={"collections":"landsat-c2-l2",
        "bbox":f"{w},{s},{e},{n}", "datetime":f"{DAY}T00:00:00Z/{DAY}T23:59:59Z", "limit":85})
    more=[x["href"] for x in b["links"] if x["rel"]=="next"]
    second=js(more[0],140_000)[0]["features"] if more else []
    return {"s2":dict(ah, records=len(a["value"]), more=bool(a.get("@odata.nextLink")),
                      times_utc=sorted({r["ContentDate"]["Start"] for r in a["value"]})),
            "landsat":dict(bh, records=b["numberMatched"], next_page_records=len(second),
                           times_utc=sorted({r["properties"]["datetime"] for r in b["features"]+second}))}


def ices(poly):
    w,s,e,n=poly.bounds
    bounds=dict(longitudeWest=w,longitudeEast=e,latitudeSouth=s,latitudeNorth=n)
    dates=[f"{DAY}T00:00:00Z","2024-07-14T00:00:00Z"]
    tight=[f"{DAY}T18:20:26Z",f"{DAY}T18:26:58Z"]
    control, control_http=js(ICE+"GetStationListForAP/58J3/2021-07-27/2021-08-09", 150_000)
    p=control[len(control)//2]
    control_time=datetime.fromisoformat(p["time"])
    control_bounds=dict(longitudeWest=p["longitude"]-.25,longitudeEast=p["longitude"]+.25,
                        latitudeSouth=p["latitude"]-.25,latitudeNorth=p["latitude"]+.25)
    t=[(control_time+timedelta(minutes=i)).isoformat()+"Z" for i in (-30,30)]
    def bounded(task):
        key,dataset,region,times=task
        try:
            a, http=js(ICE+"GetStationList", 140_000, params={"pageSize":20},
                       body=dict(region,dataset=dataset,dateFrom=times[0],dateTo=times[1]))
            return key,dict(http, catalogue_rows=a["count"], pages=a["totalPages"])
        except (requests.RequestException, ValueError) as exc:
            return key, {"exception":type(exc).__name__}
    types=["CTD","ICE","IROC","XB","ZP","ZS","ZT"]
    tests=[(d+"_"+key,d,bounds,v) for d in types for key,v in (("same_day",dates),("near_pass",tight))]
    tests.append(("CTD_control","CTD",control_bounds,t))
    with ThreadPoolExecutor(7) as pool:
        return dict(pool.map(bounded,tests)) | {"control_platform_response":dict(control_http,records=len(control))}


def baltic_mission(_):
    base="https://erddap.observations.voiceoftheocean.org/erddap/"
    meta, http=js(base+"info/delayed_SEA066_M67/index.json", 130_000, direct=True)
    attrs=("time_coverage_start","time_coverage_end","geospatial_lat_min","geospatial_lat_max",
           "geospatial_lon_min","geospatial_lon_max")
    coverage={x[2]:x[4] for x in meta["table"]["rows"] if x[2] in attrs}
    b, window=fetch(base+"tabledap/delayed_SEA066_M67.csv?time,latitude,longitude,depth"+
                    "&time%3E=2025-07-24T04:57:00Z&time%3C=2025-07-24T05:03:30Z",
                    10_000, accepted_errors=(404,))
    window["outside_published_time_range"]=window["status"]==404 and b"outside of the variable" in b
    return {"dataset":"delayed_SEA066_M67", "metadata":http, "coverage":coverage, "window":window}


def main():
    poly, result=radar()
    jobs=[underway,buoy,optical,ices,baltic_mission]
    receipt={"radar":result}
    with ThreadPoolExecutor(4) as pool:
        pending={fn.__name__:pool.submit(fn,poly) for fn in jobs}
        for key, item in pending.items():
            try:
                receipt[key]=item.result()
            except (ValueError, requests.RequestException) as exc:
                receipt[key]={"exception":type(exc).__name__, "detail":str(exc)}
    dest=Path(__file__).with_name("receipt.json")
    dest.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(receipt,ensure_ascii=False))


if __name__=="__main__":
    main()
