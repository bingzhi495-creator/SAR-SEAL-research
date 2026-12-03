"""Bounded, public Chile 2025-03-31 vessel position and Sentinel-1C IW admission."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np
import requests
from shapely.geometry import Point,shape
import zstandard

CATALOG = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
STEM = "S1C_IW_RAW__0SDV_20250331T094256_20250331T094329_001683_002CF3_C426"
BASE = "https://www.sernapesca.cl/app/uploads/2025/03/"
ECHO = ("https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
        "s1c-iw-raw-s-vh-20250331t094256-20250331t094329-001683-002cf3.zarr/burst_0/echo/")
FILES = {
    "aquaculture": ("report_30_20250331_acuicultura.csv", 9388892, '"67eac89c-8f435c"'),
    "artisanal": ("report_31_20250331_flota_artesanal.csv", 5280342, '"67eac8dd-509256"'),
    "industrial": ("report_32_20250331_flota_industrial.csv", 1398673, '"67eac911-155791"'),
    "transport": ("report_33_20250331_flota_transportadoras.csv", 739591, '"67eac945-b4907"'),
}
CAP_VMS = 17 * 1024**2


def get_catalogue():
    with requests.get(CATALOG, params={"$filter":f"Name eq '{STEM}.SAFE'","$top":2},
                      headers={"Accept-Encoding":"identity"},stream=True,timeout=(5,12)) as r:
        r.raise_for_status()
        payload = r.raw.read(16001,decode_content=False)
        assert len(payload) < 16001
    entry, = json.loads(payload)["value"]
    assert entry["Name"] == STEM + ".SAFE"
    area = shape(entry["GeoFootprint"])
    clocks = tuple(datetime.fromisoformat(entry["ContentDate"][k].removesuffix("Z")) for k in ("Start","End"))
    return area,clocks,dict(product=STEM,catalogue=CATALOG,cdse_id=entry["Id"],
                            utc=entry["ContentDate"],footprint_public=entry["GeoFootprint"])


def first_echo():
    with requests.get(ECHO + "zarr.json",headers={"Accept-Encoding":"identity"},stream=True,timeout=(5,12)) as r:
        r.raise_for_status()
        meta = r.raw.read(4097)
        assert len(meta) <= 4096
    array = json.loads(meta)
    rows,cols = array["chunk_grid"]["configuration"]["chunk_shape"]
    assert array["data_type"] == "complex64" and rows > 0 and cols > 0
    with requests.get(ECHO + "c/0/0",headers={"Range":"bytes=0-187891","Accept-Encoding":"identity"},
                      stream=True,timeout=(5,15)) as r:
        assert r.status_code == 206 and r.headers.get("Content-Range") == "bytes 0-187891/187892"
        assert r.headers.get("Content-Length") == "187892" and r.headers.get("ETag")
        payload = r.raw.read(187893)
        assert len(payload) == 187892
        etag = r.headers["ETag"]
    values = np.frombuffer(zstandard.ZstdDecompressor().decompress(payload,max_output_size=rows*cols*8),dtype="<c8")
    assert values.size == rows*cols and np.isfinite(values).all() and np.count_nonzero(values)>0
    return dict(source=ECHO + "c/0/0", zarr_shape=array["shape"],chunk_shape=[rows,cols], received_bytes=len(payload),
                etag=etag, compressed_sha256=sha256(payload).hexdigest(), verified_finite_complex_samples=int(values.size),
                verified_nonzero_complex_samples=int(np.count_nonzero(values)), full_scene_received=False, disk_payload_bytes=0)


def fleet(name, area, clocks):
    identify, bytes_expected, etag = FILES[name]
    dl = BASE + identify
    windows = (30,60,180,600,3600,7200)
    left,right = clocks
    mid = left + (right-left)/2
    first,last = None,None
    coordinate_flags = 0
    x0,y0,x1,y1 = area.bounds
    near = {"csv_utc":defaultdict(set),"csv_local_alt_utc_minus3":defaultdict(set)}
    n = 0
    nominal_total = 0
    dates = Counter()
    transmit = Counter()
    full_bytes = 0
    digest = sha256()
    with requests.get(dl,headers={"Range":f"bytes=0-{bytes_expected-1}","If-Match":etag,
                                 "Accept-Encoding":"identity"},stream=True,timeout=(5,23)) as r:
        assert r.status_code == 206 and r.headers.get("Content-Range") == f"bytes 0-{bytes_expected-1}/{bytes_expected}"
        assert r.headers.get("ETag") == etag and int(r.headers.get("Content-Length",0)) == bytes_expected
        assert r.headers.get("Content-Encoding","identity") == "identity"
        pending = b""
        header = None
        for segment in r.iter_content(chunk_size=262144):
            full_bytes += len(segment)
            assert full_bytes <= bytes_expected
            digest.update(segment)
            data = pending + segment
            if b"\n" not in data:
                pending = data
                continue
            complete,pending = data.rsplit(b"\n",1)
            if full_bytes == bytes_expected and pending.strip():
                complete += b"\n" + pending
                pending = b""
            reader = csv.reader(io.StringIO(complete.decode("utf-8-sig" if header is None else "utf-8")),delimiter=";")
            if header is None:
                header = {key:i for i,key in enumerate(next(reader))}
            for record in reader:
                if not record:
                    continue
                try:
                    t = datetime.strptime(record[header["Location date"]],"%d/%m/%Y %H:%M:%S")
                    lon = float(record[header["Longitude"]].strip().removesuffix(chr(176)).replace(",","."))
                    lat = float(record[header["Latitude"]].strip().removesuffix(chr(176)).replace(",","."))
                    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
                        raise ValueError("coordinates")
                except (ValueError,IndexError):
                    coordinate_flags += 1
                    continue
                n += 1
                first = min(first,t) if first else t
                last = max(last,t) if last else t
                dates[t.date().isoformat()] += 1
                if not (x0 <= lon <= x1 and y0 <= lat <= y1 and area.covers(Point(lon,lat))):
                    continue
                nominal_total += 1
                transmit[record[header["Source"]]] += 1
                ident = record[header["Radio Call Sign (RC)"]].strip()
                if not ident:
                    continue
                try:
                    speed = float(record[header["Speed (kt)"]].strip().removesuffix(" kt").replace(",","."))
                except ValueError:
                    speed = float("nan")
                moving = 1 <= speed <= 50
                for key, dt in (("csv_utc",t),("csv_local_alt_utc_minus3",t+timedelta(hours=3))):
                    if abs((dt-mid).total_seconds()) <= max(windows):
                        near[key][ident].add((dt,lon,lat,moving))
    assert full_bytes == bytes_expected and not pending.strip()
    return near,dict(source=dl,accepted_bytes=full_bytes,etag=etag,sha256=digest.hexdigest(),
                     valid_rows=n, invalid_or_unparsed_rows=coordinate_flags, dates=dict(dates),
                     raw_clock_min=first.isoformat() if first else None, raw_clock_max=last.isoformat() if last else None,
                     nominal_footprint_total=nominal_total, nominal_position_sources=dict(transmit))


def counts(sets, clocks):
    start,end = clocks
    mid = start + (end-start)/2
    result = {}
    for key, rows in sets.items():
        stats = {}
        for seconds in (30,60,180,600,3600,7200):
            before,after,seen,moving = set(),set(),set(),set()
            hits = 0
            for ident, logs in rows.items():
                for dt,_,_,motion in logs:
                    if abs((dt-mid).total_seconds()) > seconds:
                        continue
                    hits += 1
                    seen.add(ident)
                    if motion:
                        moving.add(ident)
                        if dt <= mid: before.add(ident)
                        if dt >= mid: after.add(ident)
            stats[str(seconds)] = dict(unique_position_rows=hits,unique_vessels=len(seen),unique_moving_vessels=len(moving),
                                       moving_with_reports_both_sides=len(before & after))
        target = [k for k, track in rows.items() if any(start <= p[0] <= end for p in track)]
        stats["during_raw"] = dict(unique_vessels=len(target))
        clocks_before = [p[0] for t in rows.values() for p in t if p[0] <= mid]
        clocks_after = [p[0] for t in rows.values() for p in t if p[0] >= mid]
        stats["nearest_record_seconds"] = {"before":(mid-max(clocks_before)).total_seconds() if clocks_before else None,
                                            "after":(min(clocks_after)-mid).total_seconds() if clocks_after else None}
        result[key] = stats
    return result


def run():
    assert sum(i[1] for i in FILES.values()) <= CAP_VMS
    area, clocks, meta = get_catalogue()
    result = {}
    joined = defaultdict(lambda:defaultdict(set))
    with ThreadPoolExecutor(5) as pool:
        f = pool.submit(first_echo)
        jobs = {name:pool.submit(fleet,name,area,clocks) for name in FILES}
        for name, job in jobs.items():
            sets,receipt = job.result()
            receipt["identified_tracks"] = counts(sets,clocks)
            print(name,receipt["valid_rows"],receipt["raw_clock_min"],receipt["raw_clock_max"],
                  receipt["nominal_footprint_total"],receipt["identified_tracks"]["csv_utc"]["180"],flush=True)
            result[name] = receipt
            for mode,tracks in sets.items():
                for ident,series in tracks.items():joined[mode][ident].update(series)
        waveform = f.result()
    return dict(radar=meta, waveform=waveform, fleet_reports=result, combined_reference=counts(joined,clocks),
                clock_note="CSV Location date has no explicit offset: Chilean government VMS method documents GMT/UTC. UTC minus 3 alternative shown for sensitivity.",
                vms_total_bytes=sum(v["accepted_bytes"] for v in result.values()), retained_vessel_rows=0,
                full_rd_area_scored=False, confirmed_detector_pairs=0)


if __name__ == "__main__":
    receipt = run()
    with Path(__file__).with_name("receipt.json").open("x", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print(json.dumps(receipt["combined_reference"],allow_nan=False),flush=True)
