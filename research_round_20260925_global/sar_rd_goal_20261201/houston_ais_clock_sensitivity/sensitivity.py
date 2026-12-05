"""Replay the exact public AIS prefix with a prebound timing sensitivity test."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import io
import json
from math import asin, atan2, cos, degrees, radians, sin, sqrt
from pathlib import Path
import re
from time import sleep

import requests
from shapely import from_wkb
from shapely.geometry import Point, shape
import zstandard

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PREVIOUS = PUBLIC / "houston_ais_scene_coverage"
CENTER = PUBLIC / "houston_056f_exact_grd_pair" / "receipt.json"
RADIUS = 6_371_008.8
KNOT = 1852 / 3600
PREFIX = 4 * 1024 * 1024
OBJECT_BYTES = 186_214_844
CLOCK_GATES = (15, 30)
BRACKET_GATES = (30, 45, 60)
DISPLACEMENT_GATES = (120, 200)
BUCKETS = ("direct", "near15", "near30", "bracket30", "bracket45", "bracket60",
           "tight_union", "bracket60_velocity_readable", "bracket60_velocity120",
           "bracket60_velocity200", "bracket60_reverse120", "bracket60_reverse200",
           "direct_or_bracket60_velocity120", "direct_or_bracket60_velocity200")


def load(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8",newline="\n")


def utc(text):
    result = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return result if result.tzinfo else result.replace(tzinfo=timezone.utc)


def fetch_ranges(url, etag):
    def grab(bounds):
        first, last = bounds
        headers = {"Range":f"bytes={first}-{last}","If-Match":etag,"Accept-Encoding":"identity"}
        for attempt in range(3):
            try:
                with requests.get(url, headers=headers, timeout=(10,40), stream=True) as response:
                    response.raise_for_status()
                    if (response.status_code != 206 or response.headers.get("ETag") != etag or
                            response.headers.get("Content-Range") != f"bytes {first}-{last}/{OBJECT_BYTES}"):
                        raise ValueError("The official object or requested byte scope changed")
                    data = response.raw.read(last-first+2, decode_content=False)
                    if len(data) != last-first+1:
                        raise ValueError("Incomplete exact prefix range")
                    return data
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError):
                if attempt == 2:
                    raise
                sleep(1 + attempt)

    span = PREFIX // 2
    with ThreadPoolExecutor(max_workers=2) as pool:
        return b"".join(pool.map(grab,[(0,span-1),(span,PREFIX-1)]))


def records(prefix, chart, center):
    context = zstandard.ZstdDecompressor()
    remaining = prefix
    parts = []
    while remaining:
        decoder = context.decompressobj()
        parts.append(decoder.decompress(remaining))
        remaining = decoder.unused_data if decoder.eof else b""
    stream = io.StringIO(b"".join(parts).rsplit(b"\n",1)[0].decode("utf-8-sig"),newline="")
    reader = csv.reader(stream,strict=True)
    names = [re.sub("[^a-z]","",field.casefold()) for field in next(reader)]
    ids = [names.index(next(n for n in variants if n in names)) for variants in
           (("mmsi",),("basedatetime",),("longitude","lon"),("latitude","lat"),
            ("vesseltype",),("sog","speedoverground"),("cog","courseoverground"))]
    west,south,east,north=chart.buffer(.018).bounds
    low=(center-timedelta(seconds=180)).strftime("%Y-%m-%d %H:%M:%S")
    high=(center+timedelta(seconds=180)).strftime("%Y-%m-%d %H:%M:%S")
    regional=defaultdict(dict)
    total = national = 0
    for row in reader:
        total += 1
        identity,stamp,x,y,kind,speed,course=(row[j] for j in ids)
        stamp=stamp.replace("T"," ")
        if not low<=stamp[:19]<=high:
            continue
        national += 1
        try:
            x,y,when=float(x),float(y),utc(stamp).timestamp()
        except ValueError:
            continue
        if (abs(when-center.timestamp())>180 or not(west<=x<=east and south<=y<=north)
                or len(identity)!=9 or not identity.isascii() or not identity.isdecimal()):
            continue
        try:
            kind=int(kind)
        except ValueError:
            kind=-1
        try:
            speed=float(speed)
        except ValueError:
            speed=-1
        try:
            course=float(course)
        except ValueError:
            course=-1
        moving=speed>=1
        row_id=when,x,y,kind,moving
        velocity=(speed,course)
        grouped=regional[identity]
        grouped[row_id]=velocity if row_id not in grouped or grouped[row_id]==velocity else None
    return regional,total,national


def civilian(code):
    return code in (30,31,32,52) or 60<=code<=89


def destination(position, bearing, distance):
    if not distance:
        return position
    lon,lat=map(radians,position)
    angle=radians(bearing)
    step=distance/RADIUS
    lat_new=asin(sin(lat)*cos(step)+cos(lat)*sin(step)*cos(angle))
    lon_new=lon+atan2(sin(angle)*sin(step)*cos(lat),cos(step)-sin(lat)*sin(lat_new))
    return degrees(lon_new),degrees(lat_new)


def separation(a,b):
    x,y=map(radians,a)
    u,v=map(radians,b)
    return 2*RADIUS*asin(min(1,sqrt(sin((y-v)/2)**2+cos(y)*cos(v)*sin((x-u)/2)**2)))


def predict(row, velocity, center, sign):
    if velocity is None:
        return None
    speed,course=velocity
    if not 0<=speed<=100:
        return None
    if speed<1:
        return row[1:3]
    if not 0<=course<360:
        return None
    return destination(row[1:3],course,sign*KNOT*speed*(center-row[0]))


def classify(tracks, bounds, left, right):
    center = (left+right)/2
    out = {name:{} for name in BUCKETS}
    for identifier, grouped in tracks.items():
        rows=sorted(grouped)
        if not rows or not civilian(rows[0][3]) or any(r[3]!=rows[0][3] for r in rows):
            continue
        if any(a[0]==b[0] for a,b in zip(rows,rows[1:])):
            continue
        known=[r for r in rows if bounds.covers(Point(r[1:3]))]
        direct=[r for r in known if left<=r[0]<=right]
        if direct:
            out["direct"][identifier]=min(direct,key=lambda r:abs(r[0]-center))[4]
        for gate in CLOCK_GATES:
            near=[r for r in known if abs(r[0]-center)<=gate]
            if near:
                out[f"near{gate}"][identifier]=min(near,key=lambda r:abs(r[0]-center))[4]
        before=[r for r in rows if r[0]<=center]
        after=[r for r in rows if r[0]>center]
        if not before or not after:
            continue
        a,b=before[-1],after[0]
        width=max(center-a[0],b[0]-center)
        if width>60:
            continue
        frac=(center-a[0])/(b[0]-a[0])
        linear=(a[1]+frac*(b[1]-a[1]),a[2]+frac*(b[2]-a[2]))
        if not bounds.covers(Point(linear)):
            continue
        moving=a[4] and b[4]
        for gate in BRACKET_GATES:
            if width<=gate:
                out[f"bracket{gate}"][identifier]=moving
        for sign,label in ((1,"velocity"),(-1,"reverse")):
            p0,p1=(predict(row,grouped[row],center,sign) for row in (a,b))
            if p0 is None or p1 is None:
                continue
            if sign==1:
                out["bracket60_velocity_readable"][identifier]=moving
            error=max(separation(linear,p0),separation(linear,p1))
            for gate in DISPLACEMENT_GATES:
                if error<=gate:
                    out[f"bracket60_{label}{gate}"][identifier]=moving
    for new,family in (("tight_union",("direct","near30","bracket60")),
                       ("direct_or_bracket60_velocity120",("direct","bracket60_velocity120")),
                       ("direct_or_bracket60_velocity200",("direct","bracket60_velocity200"))):
        for source in family:
            for identifier,moving in out[source].items():
                out[new][identifier]=out[new].get(identifier,False) or moving
    return out


def aggregate(categories):
    return {name:dict(civil=len(group),civil_1kn=sum(group.values())) for name,group in categories.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chart_wkb",type=Path)
    parser.add_argument("bursts_geojson",type=Path)
    args=parser.parse_args()
    prior=load(PREVIOUS/"results.json")
    lock=load(PREVIOUS/"lock.json")
    draw, shapes=args.chart_wkb.read_bytes(),args.bursts_geojson.read_bytes()
    assert sha256(draw).hexdigest()==lock["chart_sha256"] and sha256(shapes).hexdigest()==lock["burst_sha256"]
    chart=from_wkb(draw)
    date=load(CENTER)["raw"]
    a,b=(utc(date[key]) for key in ("catalogue_start_utc","catalogue_end_utc"))
    center=a+(b-a)/2
    config=dict(protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                scene_scope_lock_sha256=sha256((PREVIOUS/"lock.json").read_bytes()).hexdigest(),
                chart_sha256=lock["chart_sha256"],burst_sha256=lock["burst_sha256"],
                expected_prefix_sha256=prior["prefix"]["prefix_sha256"],prefix_bytes=PREFIX,
                source=lock["source"],etag=lock["etag"],goals_formally_scored=False)
    path=HERE/"lock.json"
    write(path,config)
    prefix=fetch_ranges(lock["source"],lock["etag"])
    assert sha256(prefix).hexdigest()==config["expected_prefix_sha256"]
    tracks,count,national=records(prefix,chart,center)
    assert (count,national)==(prior["prefix"]["rows"],prior["prefix"]["national_near_time_rows"])
    union={name:{} for name in BUCKETS}
    bursts={}
    for feature in json.loads(shapes)["features"]:
        p=feature["properties"]
        key=f'{p["iw"]}_{p["burst"]}'
        limits=[utc(p[k]).timestamp() for k in ("start_utc","end_utc")]
        area=shape(feature["geometry"]).intersection(chart)
        selected=classify(tracks,area,*limits)
        bursts[key]=aggregate(selected)
        assert bursts[key]["tight_union"]==prior["per_burst"][key]["tight_union"]
        for label,group in selected.items():
            for identifier,moving in group.items():
                union[label][identifier]=union[label].get(identifier,False) or moving
    assert len(bursts)==27
    sums=aggregate(union)
    assert sums["tight_union"]==prior["all_bursts"]
    output=dict(lock_sha256=sha256(path.read_bytes()).hexdigest(),by_burst=bursts,distinct=sums,
                scope="verified_four_mib_prefix",archive_rows_read=count,national_target_window_rows=national,
                publisher_range_checks=2,raw_payload_saved=False,individual_records_saved=False,
                same_acquisition_native_rd_coverage_verified=False,formal_scored=False)
    write(HERE/"results.json",output)
    print(json.dumps(sums))


if __name__=="__main__":
    main()
