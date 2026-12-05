"""Stream the verified NOAA object again to cover all 27 Houston IW catalog bursts."""
import argparse
from collections import defaultdict
import csv
from datetime import timedelta
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import sys

import requests
from shapely import from_wkb
from shapely.geometry import shape
import zstandard

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SENSITIVITY = PUBLIC / "houston_ais_clock_sensitivity"
sys.path.insert(0,str(SENSITIVITY))
from sensitivity import BUCKETS, aggregate, classify, load, utc, write

FULL = PUBLIC / "houston_full_ais_time"
SCENE = PUBLIC / "houston_ais_scene_coverage"
SOURCE = PUBLIC / "houston_056f_exact_grd_pair" / "receipt.json"
REPORT_STEP = 32 * 1024 * 1024


class DigestStream(io.RawIOBase):
    def __init__(self, response, size):
        self.response = response
        self.size = size
        self.checked = 0
        self.hash = sha256()

    def readable(self):
        return True

    def readinto(self, destination):
        body = self.response.read(min(len(destination),2**20),decode_content=False)
        size = len(body)
        if self.checked // REPORT_STEP != (self.checked + size) // REPORT_STEP:
            print(f"Whole-scene replay verified {self.checked + size:,} compressed bytes",flush=True)
        self.checked += size
        if self.checked > self.size:
            raise ValueError("The official object exceeded the locked file length")
        self.hash.update(body)
        destination[:size] = body
        return size


def parse_records(text, bounds, center):
    header_reader=csv.reader(text,strict=True)
    columns=[re.sub("[^a-z]","",name.casefold()) for name in next(header_reader)]
    fields=(("mmsi",),("basedatetime",),("longitude","lon"),("latitude","lat"),
            ("vesseltype",),("sog","speedoverground"),("cog","courseoverground"))
    ix=[columns.index(next(n for n in options if n in columns)) for options in fields]
    west,south,east,north=bounds
    low=(center-timedelta(seconds=180)).strftime("%Y-%m-%d %H:%M:%S")
    high=(center+timedelta(seconds=180)).strftime("%Y-%m-%d %H:%M:%S")
    regional=defaultdict(dict)
    total=national=0
    for row in header_reader:
        total+=1
        identity,stamp,x,y,kind,speed,course=(row[j] for j in ix)
        stamp=stamp.replace("T"," ")
        if not low<=stamp[:19]<=high:
            continue
        national+=1
        try:
            x,y,when=float(x),float(y),utc(stamp).timestamp()
        except ValueError:
            continue
        if (abs(when-center.timestamp())>180 or not (west<=x<=east and south<=y<=north)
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
        record=when,x,y,kind,speed>=1
        velocity=speed,course
        entries=regional[identity]
        entries[record]=velocity if record not in entries or entries[record]==velocity else None
    return regional,total,national


def scan(url,etag,expected,chart,center):
    size=expected["transfer"]["source_bytes"]
    headers={"If-Match":etag,"Accept-Encoding":"identity"}
    with requests.get(url,headers=headers,stream=True,timeout=(12,90)) as response:
        response.raise_for_status()
        advertised=response.headers.get("Content-Length")
        if (response.status_code!=200 or response.headers.get("ETag")!=etag or
                advertised is not None and int(advertised)!=size):
            raise ValueError("The official source does not match the first whole archive")
        compressed=DigestStream(response.raw,size)
        decoder=zstandard.ZstdDecompressor().stream_reader(compressed,read_across_frames=True)
        with io.TextIOWrapper(io.BufferedReader(decoder),encoding="utf-8-sig",newline="") as text:
            regional,total,national=parse_records(text,chart.buffer(.018).bounds,center)
        digest=compressed.hash.hexdigest()
        if compressed.checked!=size or digest!=expected["source_sha256"]:
            raise ValueError("Incomplete or different whole-day source bytes")
    assert (total,national)==(expected["transfer"]["rows"],expected["transfer"]["national_near_time_rows"])
    return regional,total,national,digest


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("chart_wkb",type=Path)
    cli.add_argument("burst_geojson",type=Path)
    args=cli.parse_args()
    earlier=load(FULL/"results.json")
    if not earlier["source_whole_day_read"] or earlier["formal_scored"]:
        raise ValueError("The first archive read must be terminal and anonymous")
    prior=load(SCENE/"lock.json")
    mask,geometry=args.chart_wkb.read_bytes(),args.burst_geojson.read_bytes()
    assert sha256(mask).hexdigest()==prior["chart_sha256"] and sha256(geometry).hexdigest()==prior["burst_sha256"]
    features=json.loads(geometry)["features"]
    chart=from_wkb(mask)
    raw=load(SOURCE)["raw"]
    begin,end=(utc(raw[x]) for x in ("catalogue_start_utc","catalogue_end_utc"))
    center=begin+(end-begin)/2
    lock=dict(full_archive_source_sha256=earlier["source_sha256"],chart=prior["chart_sha256"],
              bursts=prior["burst_sha256"],bursts_in_plan=len(features),
              nationwide_time_padding_s=180,formal_scored=False,
              protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest())
    lock_path=HERE/"lock.json"
    write(lock_path,lock)
    regional,total,national,digest=scan(prior["source"],prior["etag"],earlier,chart,center)
    pooled={key:{} for key in BUCKETS}
    detailed={}
    for f in features:
        prop=f["properties"]
        key=f'{prop["iw"]}_{prop["burst"]}'
        window=[utc(prop[s]).timestamp() for s in ("start_utc","end_utc")]
        selected=classify(regional,shape(f["geometry"]).intersection(chart),*window)
        detailed[key]=aggregate(selected)
        for name,by_vessel in selected.items():
            for identity,moving in by_vessel.items():
                pooled[name][identity]=pooled[name].get(identity,False) or moving
    assert len(detailed)==27
    result=dict(lock_sha256=sha256(lock_path.read_bytes()).hexdigest(),
                source_sha256=digest,source_whole_day_matched=True,whole_day_rows=total,
                national_near_time_rows=national,all_bursts=aggregate(pooled),by_burst=detailed,
                raw_data_saved=False,reference_identifiers_saved=False,actual_rd_area_km2=None,formal_scored=False)
    write(HERE/"results.json",result)
    print(json.dumps(result["all_bursts"]))


if __name__=="__main__":
    main()
