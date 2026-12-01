"""Anonymous historic research-vessel and marine-report coverage, returning counts only."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlencode, urljoin
import xml.etree.ElementTree as ET

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

CATALOG = "https://tds.coaps.fsu.edu/thredds/catalog/samos/data/{}/catalog.xml"
DAP = "https://tds.coaps.fsu.edu/thredds/dodsC/"
MARINE = "https://www.ncei.noaa.gov/access/services/data/v1"
XLINK = "{http://www.w3.org/1999/xlink}href"
DAYS = {"20200824": ("05:21:55", "05:22:25"), "20200910": ("05:30:04", "05:30:34")}
GRADES = ("research", "intermediate", "quick")


def get(url, cache):
    path = cache / sha256(url.encode()).hexdigest()
    if not path.exists():
        with requests.Session() as s:
            s.trust_env = False
            retry = Retry(total=3, backoff_factor=0.7, status_forcelist=(429, 500, 502, 503, 504))
            s.mount("https://", HTTPAdapter(max_retries=retry))
            r = s.get(url, timeout=(15, 50))
            r.raise_for_status()
            assert len(r.content) < 5_000_000
            path.write_bytes(r.content)
    return path.read_bytes()


def nodes(url, cache, label):
    root = ET.fromstring(get(url, cache))
    assert root.tag.endswith("}catalog")
    return root.findall(".//{*}" + label)


def archives(cache):
    stats, all_files = {}, defaultdict(list)
    for rank, grade in enumerate(GRADES):
        catalog = CATALOG.format(grade)
        vessels = [urljoin(catalog, n.attrib[XLINK]) for n in nodes(catalog, cache, "catalogRef")]

        def one_vessel(url):
            years = [urljoin(url, n.attrib[XLINK]) for n in nodes(url, cache, "catalogRef")
                     if n.attrib[XLINK].rstrip("/") == "2020/catalog.xml"]
            assert len(years) < 2
            items = [n.get("urlPath") for year in years for n in nodes(year, cache, "dataset") if n.get("urlPath")]
            return len(years), items

        with ThreadPoolExecutor(6) as exe:
            files = list(exe.map(one_vessel, vessels))
        hits = Counter()
        for _, names in files:
            for path in names:
                for day in DAYS:
                    if "_" + day not in path:
                        continue
                    name = path.rsplit("/", 1)[1]
                    match = re.fullmatch(r"(.+)_(\d{8})v(\d+)\.nc", name)
                    assert match and match[2] == day
                    all_files[day, match[1]].append((rank, -int(match[3]), path))
                    hits[day] += 1
        stats[grade] = dict(catalogued_platforms=len(vessels), catalogues_with_2020=sum(n for n, _ in files),
                            day_file_versions={day:hits[day] for day in DAYS})
    return stats, {key:min(versions) for key, versions in all_files.items()}


def times(day):
    date = datetime.strptime(day, "%Y%m%d").date().isoformat()
    return [datetime.fromisoformat(date + "T" + t).replace(tzinfo=timezone.utc) for t in DAYS[day]]


def position_arrays(path, cache):
    base = DAP + path
    metadata = get(base + ".das", cache).decode()
    assert re.search(r'String units "minutes since (1-1-1980|1980-01-01) 00:00(:00)? UTC"', metadata, re.I)
    raw = get(base + ".ascii?time,lat,lon", cache).decode().split("---------------------------------------------")[1]
    result = {}
    for key in ["time", "lat", "lon"]:
        m = re.search(r"^" + key + r"\[(\d+)\]\s*\n([^\n]+)", raw, re.M)
        values = np.fromstring(m[2], sep=",", dtype="float64")
        assert len(values) == int(m[1])
        result[key] = values
    assert len(result["time"]) == len(result["lat"]) == len(result["lon"])
    return result


def report_coverage(day, project, data, picks, cache):
    import shapely
    from shapely.geometry import shape
    from shapely.ops import transform
    from pyproj import Transformer

    project_file = project / "later_acquisitions" / day / "private/water_ne.geojson"
    water = shape(json.loads(project_file.read_text(encoding="utf8"))["features"][0]["geometry"])
    forward = Transformer.from_crs(4326, 32631, always_xy=True)
    sea = transform(forward.transform, water)
    # Every physical cell in the existing search mask has its centre in this sea geometry.
    # A 250-m outer bound also covers 200-m association plus 20-m pixel corners.
    geographic_guard = sea.buffer(250)
    scene_start, scene_end = times(day)
    since = datetime(1980,1,1,tzinfo=timezone.utc)
    lo, hi = ((t-since).total_seconds() for t in (scene_start,scene_end))
    c = Counter()
    versions = Counter()
    def masks(lon, lat):
        xx, yy = forward.transform(lon, lat)
        good = np.isfinite(xx) & np.isfinite(yy)
        guard = np.zeros(len(lat), dtype=bool)
        nominal = np.zeros_like(guard)
        guard[good] = shapely.intersects_xy(geographic_guard, np.array(xx)[good], np.array(yy)[good])
        nominal[good] = shapely.intersects_xy(sea, np.array(xx)[good], np.array(yy)[good])
        return guard, nominal
    for (d, _), (rank, _, path) in sorted(picks.items()):
        if d != day:
            continue
        versions[GRADES[rank]] += 1
        a = position_arrays(path, cache)
        valid = np.isfinite(a["lat"]) & np.isfinite(a["lon"]) & (abs(a["lat"]) <= 90) & (a["lon"] >= -180) & (a["lon"] <= 360)
        time = 60 * a["time"][valid]
        t0 = lo - (scene_start.hour * 3600 + scene_start.minute * 60 + scene_start.second)
        assert np.all((time >= t0) & (time < t0 + 86400))
        assert len(np.unique(time)) == len(time)
        delta = np.maximum.reduce([lo - time, time - hi, np.zeros(len(time))])
        g, n = masks((a["lon"][valid] + 180) % 360 - 180, a["lat"][valid])
        c.update(files=1,valid_minutes=int(valid.sum()),within_30s_global=int((delta<=30).sum()),
                 platforms_within_30s_global=int((delta<=30).any()),within_5min_global=int((delta<=300).sum()),
                 same_day_in_nominal=int(n.sum()),same_day_in_outer_guard=int(g.sum()),
                 within_30s_outer_guard=int((g & (delta<=30)).sum()),within_5min_outer_guard=int((g & (delta<=300)).sum()))
    # Regional service reports for a whole UTC day. The expanded request rectangle exceeds the nominal water bounds.
    w,s,e,n = water.bounds
    assert -60 < s < n < 60 and -170 < w < e < 170
    q = dict(dataset="global-marine", startDate=scene_start.date().isoformat(), endDate=scene_start.date().isoformat(),
             boundingBox=f"{n+0.01},{w-0.01},{s-0.01},{e+0.01}", format="json", includeStationLocation="true")
    rows = json.loads(get(MARINE + "?" + urlencode(q), cache))
    assert isinstance(rows,list)
    lon,lat = [[float(i[k]) for i in rows] for k in ("LONGITUDE","LATITUDE")]
    g,n = masks(np.asarray(lon), np.asarray(lat))
    tt = [datetime.fromisoformat(row["DATE"].replace("Z","+00:00")).replace(tzinfo=timezone.utc) for row in rows]
    assert all(t.date() == scene_start.date() for t in tt)
    delta = np.array([max((scene_start-t).total_seconds(), (t-scene_end).total_seconds(), 0) for t in tt])
    reg = dict(expanded_bbox_reports=len(rows),same_day_in_nominal=int(n.sum()),same_day_in_outer_guard=int(g.sum()),
               within_30s_outer_guard=int((g & (delta<=30)).sum()),within_5min_outer_guard=int((g & (delta<=300)).sum()),
               nearest_in_outer_guard_minutes=round(float(delta[g].min()/60),2) if g.any() else None)
    active = json.loads((data/"dense_later_replay"/day/"grid.json").read_text(encoding="utf8"))
    assert c["within_5min_outer_guard"] == 0 and reg["within_5min_outer_guard"] == 0, "Run exact support/identity audit for positive spatiotemporal hits"
    return dict(utc_interval=DAYS[day],supported_area_km2=active["area_km2"],samos=dict(c),
                retained_file_grade=dict(versions),icoads=reg,additional_identified_alarms=0)


def main(project, data, out):
    sys.path.insert(0,str(project/"denmark_sar_teacher/private/geodeps"))
    cache = data/"public_identity_evidence/public_data"
    cache.mkdir(parents=True,exist_ok=True)
    inventory, picks = archives(cache)
    result = dict(catalogue=inventory, dates={d:report_coverage(d,project,data,picks,cache) for d in DAYS})
    out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=Path("E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
    p.add_argument("--data",type=Path,default=Path("D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
    p.add_argument("--out",type=Path,default=Path(__file__).with_name("coverage.json"))
    main(**vars(p.parse_args()))
