"""Audit selected public SUMD positions in memory, with no NetCDF or coordinates persisted."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import csv
from pathlib import Path
import json
import re
from urllib.parse import quote

import h5py
import numpy as np
import shapely

from check import bounded, mothers


DOWNLOAD = "https://www.ncei.noaa.gov/data/oceans/ncei/sumd/"
GOSUD = "https://erddap.ifremer.fr/erddap/tabledap/gosud"
SOURCE_CAP = 1_000_000
CONTROL = "WARL_202001_7308V1.nc"


def inspect(time, lat, lon, start, end, polygon):
    valid = np.isfinite(time) & np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 180)
    time, lat, lon = time[valid], lat[valid], lon[valid]
    covered = shapely.covers(polygon, shapely.points(lon, lat))
    low, high = start.timestamp(), end.timestamp()
    date = start.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    day = (time >= date) & (time < date+86_400)
    near = np.maximum(np.maximum(low-time, time-high), 0)
    distances = near[covered]
    unique = np.unique(time)
    return dict(rows=len(valid), valid_positions=int(valid.sum()), same_utc_day=int(day.sum()),
                same_utc_day_in_parent=int((day & covered).sum()), clock_gaps_s=np.percentile(np.diff(unique),[0,50,100]).tolist() if len(unique)>1 else [],
                time_near_counts={offset:int((near<=offset).sum()) for offset in (0,30,180)},
                time_and_parent_counts={offset:int(((near<=offset)&covered).sum()) for offset in (0,30,180)},
                nearest_parent_seconds=float(distances.min()) if len(distances) else None,
                nearest_utc_day_sample_seconds=float(near[day].min()) if day.any() else None)


def file_read(entry, scene):
    name = entry["id"].split(".")[-2]+".nc"
    year_month = name.split("_")[1]
    url = f"{DOWNLOAD}{year_month[:4]}/{year_month[4:]}/{name}"
    payload, receipt = bounded(url,SOURCE_CAP,headers={"Range":f"bytes=0-{SOURCE_CAP-1}"})
    record = dict(source_granule=name, receipt=receipt)
    if payload is None:
        return dict(record, status="unavailable")
    if receipt["status"] == 206 and receipt.get("content_range") != f"bytes 0-{len(payload)-1}/{len(payload)}":
        return dict(record,status="incomplete_range")
    if b"\x89HDF\r\n\x1a\n" != payload[:8]:
        return dict(record,status="unreadable_format")
    with h5py.File(BytesIO(payload), "r") as n:
        arrays=[n[k][...].reshape(-1) for k in ("time","lat","lon")]
        if len({len(c) for c in arrays}) != 1 or [n[k].attrs["units"] for k in ("time","lat","lon")] != [
            b"seconds since 1970-01-01 00:00:00 0:00", b"degrees_north", b"degrees_east"]:
            raise ValueError("SUMD position arrays are not on the documented UTC / WGS84 axes")
        attrs = {k: str(n.attrs[k],"utf-8") for k in ("platform","source","instrument","time_coverage_resolution") if k in n.attrs}
        qfields = [k for k in ("position_qc","POSITION_QC","time_qc","TIME_QC") if k in n]
        return dict(record, status="fully_read", source_attributes=attrs, position_clock_quality_columns=qfields,
                    **inspect(*arrays,*scene[1:]))


def gosud_fallback(scene):
    _, start, end, poly = scene
    payload, receipt = bounded(GOSUD+".dds",25_000)
    if payload is None:
        return dict(status="schema_unavailable",schema=receipt)
    names = set(re.findall(rb"\b\w+ (\w+);", payload))
    p = next((k for k in (b"platform_code",b"PLATFORM_CODE",b"platform_number",b"ship_call_sign") if k in names), None)
    if p is None:
        return dict(status="no_recognized_platform_field",schema=receipt,fields=sorted(v.decode() for v in names))
    p = p.decode()
    selector=quote(f'{p},time,latitude,longitude&{p}="VSTA3"&time>=2020-12-03T00:00:00Z&time<2020-12-04T00:00:00Z',safe=',&:')
    body, positions=bounded(GOSUD+".csv?"+selector,95_000)
    if body is None:
        return dict(status="source_not_read",schema=receipt,receipt=positions)
    rows=list(csv.DictReader(body.decode().splitlines()))
    if not rows or rows[0].get('latitude')!='degrees_north':
        return dict(status="unrecognized_positions_csv",schema=receipt,receipt=positions)
    data=[row for row in rows[1:] if row[p].strip()=='VSTA3']
    if len(data)!=len(rows)-1:
        raise ValueError("Originator's rows disagree with civil reference platform query")
    columns = [np.array([datetime.fromisoformat(row[name].replace("Z","+00:00")).timestamp()
                       if name=="time" else float(row[name]) for row in data]) for name in ("time","latitude","longitude")]
    return dict(status="fully_read",schema=receipt,receipt=positions,**inspect(*columns,start,end,poly))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("catalogue", type=Path)
    parser.add_argument("output", type=Path)
    args=parser.parse_args()
    catalog=json.loads(args.catalogue.read_bytes())
    scope=mothers(args.cache)
    with ThreadPoolExecutor(max_workers=4) as pool:
        stages = {key: [pool.submit(file_read,row,scope[key]) for row in part.get('source_files',[])]
                  for key,part in catalog.items() if key in scope}
        fallback=pool.submit(gosud_fallback,scope["82C1"])
        from shapely.geometry import box
        look = ("positive coastline control", datetime(2020,1,12,10,tzinfo=timezone.utc),
                datetime(2020,1,12,12,tzinfo=timezone.utc), box(-80.62,29.99,-79.99,30.52))
        control=pool.submit(file_read, {"id":"gov.noaa.nodc:NCEI-SUMD."+CONTROL}, look)
        results={key:[job.result() for job in tasks] for key,tasks in stages.items()}
        summary=dict(scenes=results, originator_stena_europe=fallback.result(), control=control.result(),
                     catalogue_sha256=sha256(args.catalogue.read_bytes()).hexdigest(), scored_RD=False)
    args.output.write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    for k, rows in results.items():
        print(k,[(x['source_granule'],x['status'],x.get('same_utc_day'),x.get('same_utc_day_in_parent'),x.get('time_and_parent_counts'),x.get('nearest_parent_seconds')) for x in rows])
    print('originator',summary['originator_stena_europe']);print('control',summary['control']['status'])


if __name__=="__main__":
    main()
