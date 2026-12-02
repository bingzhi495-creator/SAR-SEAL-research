"""Audit historical in-situ observations; emit aggregate counts, no individual data."""
from datetime import datetime, timedelta
from hashlib import sha256
from html import unescape
from pathlib import Path
import gzip
import json
import os
import re
import sys

import numpy as np
import requests
from shapely import intersects_xy
from shapely.geometry import Point

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SAR_RD_DATA_ROOT", "D:/SAR_PUBLIC_RD_CONTINUATION_20261201")) / HERE.name
sys.path[:0] = [str(HERE.parent / "adriatic_reference_intake"), str(DATA / "deps")]
import h5py
from admit import load_scopes
from structures import old_registry, year_end, screen

NOAA = "https://www.ncei.noaa.gov/data/international-comprehensive-ocean-atmosphere/v3/archive/nrt/daily/2022/10/"
CNR_PAGE = "https://www.ismar.cnr.it/cosa-facciamo/infrastrutture-oceanografiche/costa-romagnola-boa-meteo-oceanografica-e1/"
CNR_META = "https://zenodo.org/api/records/14748898"
MID = datetime(2022, 10, 6, 5, 19, 59, 500000)
WINDOW_SECONDS = (5 * 3600 + 19 * 60 + 13, 5 * 3600 + 20 * 60 + 46)


def small_file(name, url, limit, expected=None, byte_range=None):
    path = DATA / name
    if not path.exists():
        headers = {"Accept-Encoding": "identity"}
        params = {}
        if byte_range:
            start, end = byte_range
            headers["Range"] = f"bytes={start}-{end}"
            params["window"] = str(start)
        with requests.get(url, headers=headers, params=params, stream=True, timeout=55,
                          auth=lambda req: req) as r:
            r.raise_for_status()
            if byte_range:
                assert r.status_code == 206 and r.headers["Content-Range"] == f"bytes {start}-{end}/98476656"
            out = bytearray()
            for block in r.iter_content(65536):
                out.extend(block)
                assert len(out) <= limit
        if expected:
            assert len(out) == expected
        path.write_bytes(out)
    assert path.stat().st_size <= limit and (expected is None or path.stat().st_size == expected)
    return path


def receipt(path):
    data = path.read_bytes()
    return {"bytes": len(data), "sha256": sha256(data).hexdigest()}


def meteo_counts(hour, lat, lon, domains):
    hour, lat, lon = (np.asarray(v, dtype=np.float64) for v in (hour, lat, lon))
    valid = (np.abs(lat) <= 90) & (lon >= 0) & (lon <= 360)
    hour_valid = (hour >= 0) & (hour < 24)
    lon = (lon + 180) % 360 - 180
    # Restrict polygon calls for efficiency. NOAAs longitude is 0..360 degrees east.
    x0, y0, x1, y1 = domains["parent"].bounds
    envelope = valid & (lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1)
    reg = valid & (lon >= x0-2) & (lon <= x1+2) & (lat >= y0-2) & (lat <= y1+2)
    lo, hi = WINDOW_SECONDS
    eligible_time = hour_valid & (hour * 3600 >= lo) & (hour * 3600 <= hi)
    result = {}
    for name, area in domains.items():
        take = np.flatnonzero(envelope)
        inside = take[intersects_xy(area, lon[take], lat[take])]
        result[name] = {"all_day_reports": int(len(inside)), "overpass_with_30s_margin": int(eligible_time[inside].sum())}
    return dict(rows=len(hour), valid_geo=int(valid.sum()), valid_times=int(hour_valid.sum()),
                parent_bbox_all_day=int(envelope.sum()), bbox_plus_two_degrees_all_day=int(reg.sum()),
                global_time_reports=int(eligible_time.sum()), by_scope=result)


def read_meteo(domains):
    nc = small_file("day.nc", NOAA + "icoads3.0.2_daily_updated_d20221006_c20230801.nc", 5_111_727, 5_111_727)
    gz = small_file("day.imma.gz", NOAA + "icoads3.0.2_daily_total_updated_d20221006_c20231012.dat.gz", 16_081_919, 16_081_919)
    with h5py.File(nc) as n:
        def attr(key):
            v = n.attrs[key]
            return v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v)
        a = meteo_counts(n["HR"][:], n["lat"][:], n["lon"][:], domains)
        assert "without restriction" in attr("license")
        a.update(license=attr("license"), receipt=receipt(nc))
    hours, lats, lons = [], [], []
    with gzip.open(gz, "rb") as f:
        for line in f:
            assert (int(line[0:4]), int(line[4:6]), int(line[6:8])) == (2022,10,6)
            for dest, s, e in ((hours,8,12), (lats,12,17), (lons,17,23)):
                v = line[s:e].strip()
                dest.append(int(v)/100 if v else np.nan)
    b = meteo_counts(hours, lats, lons, domains)
    b["receipt"] = receipt(gz)
    assert a["bbox_plus_two_degrees_all_day"] > 0 and b["bbox_plus_two_degrees_all_day"] > 0
    return {"subset_updated_netcdf":a, "total_updated_imma":b,
            "same_observational_program_not_independent_coverage":True}


def buoy(domains, pairs):
    meta = json.loads(small_file("cnr_meta.json", CNR_META, 200000).read_bytes())
    entry, = meta["files"]
    assert entry["size"] == 98_476_656 and meta["metadata"]["license"]["id"] == "cc-by-nc-4.0"
    url = f"https://zenodo.org/records/14748898/files/{entry['key']}"
    part = small_file("cnr_window.csv.part", url, 230001, 230001, (96150000,96380000))
    rows = [s.decode().split(";")[:10] for s in part.read_bytes().splitlines()[1:-1]]
    times = [datetime.fromisoformat(row[3]) for row in rows]
    assert min(times).date() < MID.date() < max(times).date()
    today = [(dt,r) for dt,r in zip(times,rows) if dt.date()==MID.date()]
    reliable = sorted({dt for dt,r in today if all(np.isfinite(float(r[i].replace(",","."))) for i in (5,7,9))})
    bracket = {}
    for offset in (0,1,2):
        reading = MID + timedelta(hours=offset)
        prev = max(t for t in reliable if t <= reading)
        after = min(t for t in reliable if t >= reading)
        bracket[f"if_csv_clock_utc_plus_{offset}h"] = {
            "minutes_before":round((reading-prev).total_seconds()/60,3),
            "minutes_after":round((after-reading).total_seconds()/60,3)}
    page = unescape(small_file("cnr_page.html", CNR_PAGE, 650000).read_text(encoding="utf8"))
    match = re.search(r"GPS\s+([\d.]+)\s*N\s*[–-]\s*([\d.]+)\s*E", page)
    pt = Point(float(match[2]), float(match[1]))
    assert all(abs(float(r[0].replace(",","."))-pt.y)<.01 and abs(float(r[1].replace(",","."))-pt.x)<.01 for _,r in today)
    before = old_registry()
    common = []
    for item in year_end():
        if item["key"] not in before:
            continue
        prev, above, _ = before[item["key"]]
        now = item["pt"]
        xy = np.array(screen.project(now.x, now.y))
        old_xy = np.array(screen.project(prev.x, prev.y))
        if (above and item["year"]<=2020 and item["kind"] in ("fmi","nui") and item["detail"] in ("","stcr","scr")
            and np.linalg.norm(xy-old_xy)<=100 and domains["burst_water"].covers(now)):
            common.append(xy)
    assert len(common)==50
    d = np.linalg.norm(np.asarray(common) - np.asarray(screen.project(pt.x,pt.y)), axis=1)
    return dict(source_license=meta["metadata"]["license"]["id"], source_doi=meta["doi"], range_receipt=receipt(part),
                instrument_documentation=CNR_PAGE, day_rows=len(today),day_unique_valid_times=len(reliable),
                day_unique_full_measurement_records=len({tuple(r) for _,r in today}),
                parent_nominal_midpoint_utc=MID.isoformat()+"Z", csv_clock_has_encoded_timezone=False,
                bracket_clock_sensitivity=bracket, nominal_scopes={k:bool(g.covers(pt)) for k,g in domains.items()},
                measured_time_linked_focused_footprints_containing_site=sum(p[1][6].covers(pt) for p in pairs),
                crossdated_platform_sites_within_240m=int((d<=240).sum()),
                crossdated_platform_sites_within_1km=int((d<=1000).sum()),
                buoy_specific_radar_response_measured=False, instantaneous_sub200m_moving_ship_reference=False)


def main():
    DATA.mkdir(parents=True,exist_ok=True)
    _, _, pairs, domains, _ = load_scopes()
    output = dict(date="2022-10-06", within_scope_positive_reference_found=False,
                  actual_ship_population=None, confirmed_ship_absence=False,
                  meteorological_archive=read_meteo(domains), in_situ_anchored_buoy=buoy(domains,pairs))
    target=HERE/"results.json"
    target.write_text(json.dumps(output,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    print("Wrote anonymous day, time and scope counts.")


if __name__ == "__main__":
    main()

