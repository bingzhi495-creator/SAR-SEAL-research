"""Check public vessel and optical evidence against the exact DD75 acquisition."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import runpy
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PORTS = ("Santorini", "Thira", "Naxos", "Paros", "Mykonos", "Syros", "Lavrion", "Piraeus", "Heraklion")
STAC = "https://earth-search.aws.element84.com/v1/search"
NOAA = ("https://www.ncei.noaa.gov/data/international-comprehensive-ocean-atmosphere/v3/archive/nrt/daily/2022/10/"
        "icoads3.0.2_daily_updated_d20221025_c20230801.nc")
IMF = ("https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/Daily_Ports_Data/FeatureServer/0")
CDX = "https://web.archive.org/cdx/search/cdx"
CAMS = {"heliotopos_frame": "https://www.santorini.net/wp-content/uploads/webcam-images/caldera.jpg",
        "skyline_frame": "https://embed.skylinewebcams.com/img/1197.jpg",
        "skyline_player": "https://www.skylinewebcams.com/en/webcam/ellada/naigaio/kyklades/santorini.html"}
EXACT = ("2022-10-25T16:15:27Z", "2022-10-25T16:15:59Z")
SHORT = ("2022-10-25T16:15:27.650Z", "2022-10-25T16:15:30.738Z")
MID = 16*3600+15*60+43
DAY = "2022-10-25"
if sys.argv[1:] != ["--decode-stdin"]:
    READ = runpy.run_path(str(HERE.parent/"ballard_lock_coincident_grd_tiles"/"probe.py"))["read"]


def read_json(url, cap=200_000, params=None):
    body, rec = READ(url, cap, params=params)
    return json.loads(body), rec


def positions(cache):
    from shapely.geometry import Polygon
    CMR = "https://cmr.earthdata.nasa.gov/search/concepts/"
    radar = runpy.run_path(str(HERE.parent/"aegean_dd75_santorini_civil_clock"/"probe.py"))
    def official(name):
        e, rec = read_json(CMR+name+".json",80_000)
        pairs = []
        for group in e["polygons"]:
            points = [float(v) for v in group[0].split()]
            pairs.append(Polygon(zip(points[1::2],points[0::2])))
        return max(pairs,key=lambda p:p.area),[e["time_start"], e["time_end"]],rec
    registry = runpy.run_path(str(HERE.parent/"sarfish_holdout_honduras_reference"/"probe.py"))["registry"]
    name, major = next((n,g) for n,g in registry(cache).items() if n.endswith("DD75"))
    full, full_times, full_rec = official("G2525061474-ASF")
    short, short_times, short_rec = official("G2967381592-ASF")
    assert full.equals(major) and name.startswith("S1A_IW_RAW")
    assert list(map(dt, full_times)) == list(map(dt, EXACT))
    assert list(map(dt, short_times)) == list(map(dt, SHORT))
    return full, short, {"radar_clock_utc":full_times,"fira_burst_utc":short_times,"metadata":[full_rec, short_rec]}


def dt(iso):
    return datetime.fromisoformat(iso.replace("Z", "+00:00"))


def portwatch(full):
    from shapely.geometry import Point
    source, proof = read_json(IMF, params={"f":"pjson"})
    fields = [a["name"] for a in source["fields"]]
    assert {"portcalls","date","portname"} <= set(fields)
    assert not {"MMSI","IMO","timestamp","latitude","longitude"} & set(map(str.upper,fields))
    args = {"f":"json","where":"ISO3 = 'GRC' AND year=2022 AND month=10 AND day=25",
            "outFields":"portname,portcalls,date","returnGeometry":"true","outSR":4326,"resultRecordCount":300}
    result, receipt = read_json(IMF+"/query",params=args)
    assert "error" not in result and not result.get("exceededTransferLimit")
    seen = {f["attributes"]["portname"]: f for f in result["features"]}
    within = [f["attributes"]["portname"] for f in result["features"]
              if f.get("geometry") and full.covers(Point(f["geometry"]["x"],f["geometry"]["y"]))]
    return {"product_description":proof,"date_table":receipt,"date_rows":len(seen),"fields":fields,
            "rows_at_preset_ports":{n:seen[n]["attributes"]["portcalls"] if n in seen else None for n in PORTS},
            "all_covered_port_names":within}


def imagery(collection, period, full):
    from shapely.geometry import shape
    spec={"collections":collection,"bbox":",".join(map(str,full.bounds)),"datetime":period,"limit":50}
    rows, proof = read_json(STAC,300_000,params=spec)
    assert len(rows["features"]) == rows["context"]["matched"] == rows["context"]["returned"]
    clocks = [entry["properties"]["datetime"] for entry in rows["features"] if shape(entry["geometry"]).intersects(full)]
    return proof | {"catalogue_rows":len(rows["features"]),"intersect_exact_radar_footprint":len(clocks),
                    "closest_scene_clock_difference_seconds":min((abs((dt(t)-dt(DAY+"T16:15:43Z")).total_seconds()) for t in clocks),default=None),
                    "acquisition_utc":sorted(clocks)}


def webcams():
    from bs4 import BeautifulSoup
    listing, rec = READ("https://areadne.org/2022/webcams.html",30_000)
    soup = BeautifulSoup(listing,"html.parser")
    links = {a.get("href") for a in soup.select("a[href]")}
    assert CAMS["heliotopos_frame"] in links and CAMS["skyline_player"] in links
    assert "https://g0.ipcamlive.com/player/player.php?alias=captaingeorge" in links
    def archive(item):
        key,url=item
        q={"url":url,"from":20221024,"to":20221026,"output":"json","filter":"statuscode:200","limit":40}
        records, proof=read_json(CDX,60_000,q)
        return key,proof | {"matching_index_rows":max(0,len(records)-1)}
    with ThreadPoolExecutor(3) as pool:
        return {"contemporaneous_2022_directory":rec, "tested_public_indexes": dict(pool.map(archive,CAMS.items()))}


def ais_catalogues():
    from bs4 import BeautifulSoup
    aid, metadata = read_json("https://zenodo.org/api/records/6323416",90_000)
    abstract=BeautifulSoup(aid["metadata"]["description"],"html.parser").get_text(" ", strip=True)
    assert "2017" in abstract and "2019" in abstract and "wider area of the port of Piraeus" in abstract
    p, scope = READ("https://smartmove.aegean.gr/software/",190_000)
    lab=BeautifulSoup(p,"html.parser").get_text(" ",strip=True)
    assert "archive going back to January 2025" in lab
    p, density = READ("https://emodnet.ec.europa.eu/en/frequently-asked-questions-faq",190_000)
    doc=BeautifulSoup(p,"html.parser").get_text(" ",strip=True)
    assert "commercial licensing agreement" in doc and "AIS" in doc
    return {"Piraeus_dataset":{"metadata":metadata,"begin":"2017-05-09","end":"2019-12-26"},
            "AegeaNET_general_archive":{"metadata":scope,"begin":"2025-01"},
            "EMODnet_raw_access_policy":{"metadata":density,"public_raw_NMEA_established":False}}


def noaa_decode(body, coverage):
    import h5py
    import numpy as np
    from shapely.geometry import Polygon
    from shapely import contains_xy
    full, short = map(Polygon, coverage)
    with h5py.File(BytesIO(body)) as data:
        lat=data["lat"][:]
        lon=(data["lon"][:]+180)%360-180
        seconds=np.rint(data["HR"][:].astype(float)*3600)
        valid_date=np.array([b"".join(row)==b"20221025" for row in data["date"][:]])
        platform=data["PT"][:]
    ship=np.isin(platform,[1,2,3,4,5])
    counts={}
    for label, area, limits in (("DD75",full,(58527,58559)),("Fira_3289_IW1",short,(58527.650,58530.738))):
        inside=valid_date & contains_xy(area,lon,lat)
        exact=inside & (seconds+18>=limits[0]) & (seconds-18<=limits[1])
        gap=abs(seconds-MID)
        counts[label]={"daily_platform_count_by_type":Counter(map(int,platform[inside])),
                       "all_platforms_with_18s_resolution_no_offset":int(np.count_nonzero(exact)),
                       "ship_platforms_with_18s_resolution_no_offset":int(np.count_nonzero(exact & ship)),
                       "ship_reports_within_180s_of_DD75_mid":int(np.count_nonzero(inside & ship & (gap<=180))),
                       "shortest_ship_time_gap_to_DD75_mid_s":float(gap[inside & ship].min()) if (inside & ship).any() else None}
    return {"archive_rows":len(seconds),"areas":counts}


def noaa(full, short, hdf_python):
    data,proof=READ(NOAA,5_100_000)
    assert len(data)==4_880_870 and proof["sha256"]=="eac012cdec2dc63740623fef435c6f6100d10d2c5ad857c18cd7e471e72a97d0"
    polygons = [list(p.exterior.coords) for p in (full,short)]
    if hdf_python:
        payload=json.dumps(polygons).encode()
        done=subprocess.run([str(hdf_python),"-B",__file__,"--decode-stdin"],input=len(payload).to_bytes(4,"little")+payload+data,
                            capture_output=True,check=True)
        value=json.loads(done.stdout)
    else:
        value=noaa_decode(data,polygons)
    return proof | value


def audit(cache,hdf_python):
    full,short,bounds=positions(cache)
    hour=DAY+"T15:45:00Z/"+DAY+"T16:45:00Z"
    entire=DAY+"T00:00:00Z/"+DAY+"T23:59:59Z"
    with ThreadPoolExecutor(8) as pool:
        results={"noaa":pool.submit(noaa,full,short,hdf_python),"IMF":pool.submit(portwatch,full),
                 "webcams":pool.submit(webcams),"AIS_publications":pool.submit(ais_catalogues)}
        for name in ("sentinel-2-l2a","landsat-c2-l2"):
            for k,v in (("near",hour),("day",entire)):
                results[name+"_"+k]=pool.submit(imagery,name,v,full)
        out={k:q.result() for k,q in results.items()}
    return {"radar_scope":bounds,"independent_paths":out,"raw_nmea_for_exact_pass_found":False,
            "complete_independent_census_area_km2":0,"independent_ship_centres_added":0,"formal_score":None}


if __name__=="__main__":
    if sys.argv[1:]==["--decode-stdin"]:
        n=int.from_bytes(sys.stdin.buffer.read(4),"little")
        polygons=json.loads(sys.stdin.buffer.read(n))
        print(json.dumps(noaa_decode(sys.stdin.buffer.read(),polygons)))
    else:
        cli=argparse.ArgumentParser(description=__doc__)
        cli.add_argument("cache",type=Path)
        cli.add_argument("receipt",type=Path)
        cli.add_argument("--hdf-python",type=Path)
        args=cli.parse_args()
        result=audit(args.cache,args.hdf_python)
        args.receipt.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
