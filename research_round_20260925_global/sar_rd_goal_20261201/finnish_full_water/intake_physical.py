"""Select the registered physical cohort from published catalogs and produce real raw RD cubes."""
import argparse
from datetime import datetime
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

import shapely
from shapely.geometry import shape
from shapely.ops import unary_union

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"finnish_independent_sea"))
from select_area import SOURCE,roots,header,catalogue_matches,read,write
from echo import EPOCH
from sensor_fi import ROOT,DATA
from signals import acquire_measured,fetch,RESOLVE
from qualified_windows import windows,encode
SOURCE_DIR=DATA/"finnish_independent_sea"
CACHE=DATA/HERE.name/"private"
CACHE.mkdir(parents=True,exist_ok=True)
META=SOURCE_DIR/"metadata"
CAT=read(HERE.parent/"finnish_independent_sea/selection.json")["all_resolved"]
GROUPS=tuple(v["group"] for v in CAT if v["finnish_water_km2"]>0)


@lru_cache(maxsize=1)
def water():
    zone,=[f for f in read(DATA/"independent_public_coastal_pairs/zones.bin")["features"] if f["properties"]["mrgid"]==5676]
    border=shapely.make_valid(shape(zone["geometry"]))
    ocean=read(DATA/"independent_pass_inventory/catalog_cache/ocean.json")["features"]
    return unary_union([shapely.make_valid(shape(f["geometry"])).intersection(border) for f in ocean])


def roster():
    meta=roots(SOURCE,META)
    hs=[header(SOURCE,i,META) for i in range(meta["bursts"])]
    matched,n=catalogue_matches(SOURCE,hs,META,water())
    rows=[];features=[]
    for h,a,unique in matched:
        if a[4]<=0:continue
        g=h["i"];assert unique==1
        expected,=[v for v in CAT if v["group"]==g]
        assert h["swath"]==expected["swath"] and abs(a[4]-expected["finnish_water_km2"])<1e-7
        features.append(dict(type="Feature",properties=dict(group=g),geometry=a[6].__geo_interface__))
        p=h["packet"]
        rows.append(dict(group=g,swath=h["swath"],raw_shape=h["shape"],nominal_finnish_water_km2=a[4],
                         catalog_iou=a[7],measured_first_utc=h["first"].isoformat(),estimated_last_utc=h["last_estimate"].isoformat(),
                         decimation=p["range_decimation"],raw_swath_number=p["swath_number"],catalog_id=a[0]))
    assert sorted(r["group"] for r in rows)==sorted(GROUPS) and len(GROUPS)==14
    assert [r["group"] for r in rows if r["raw_shape"][0]<1000]==[0]
    write(CACHE/"footprints.geojson",dict(type="FeatureCollection",features=features))
    write(HERE/"source_roster.json",dict(source=SOURCE,official_total_groups=meta["bursts"],temporal_resolutions=n,
                                    read_ship_reference=False,groups=sorted(rows,key=lambda r:r["group"])))


def link_file(src,dest):
    if dest.exists():
        assert os.path.samefile(src,dest) or dest.read_bytes()==src.read_bytes()
    else:
        os.link(src,dest)


def acquire(g):
    assert g in GROUPS
    dest=CACHE/str(g);dest.mkdir(exist_ok=True)
    spec,=[r for r in read(HERE/"source_roster.json")["groups"] if r["group"]==g]
    if g==3:
        for name in ("headers.json","power.npy","clock.json"):
            link_file(SOURCE_DIR/"private/3"/name,dest/name)
        write(HERE/"signal_3.json",dict(read(HERE.parent/"finnish_independent_sea/signal.json"),reused_group_three=True))
    else:
        dec,sw=spec["decimation"],spec["raw_swath_number"]
        ratio={8:3/7,11:4/11}[dec]
        assert (spec["swath"],dec,sw) in (("IW1",8,10),("IW2",11,11))
        fs=4*37.53472224e6*ratio
        packet=json.loads(fetch(RESOLVE+SOURCE+f"/burst_{g}/zarr.json",dest/"headers.json"))["attributes"]["metadata"]
        _,_,bad,_=windows(packet)
        arguments=(g,SOURCE,META/SOURCE,EPOCH,dest,HERE/f"signal_{g}.json",spec["raw_shape"],sw,dec,fs)
        if len(bad):
            encode(*arguments,packet)
        else:
            acquire_measured(*arguments)
    summary=read(HERE/f"signal_{g}.json")
    assert summary["power_shape"][0]+summary.get("excluded_by_consecutive_header_checks",0)==(spec["raw_shape"][0]-64)//16+1
    actual=datetime.fromisoformat(summary["last_utc"])
    predicted=datetime.fromisoformat(spec["estimated_last_utc"])
    assert abs((actual-predicted).total_seconds())<2.e-5
    print("real baseline ready",g,spec["swath"],summary["power_shape"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("stage",choices=("roster","signal"));cli.add_argument("groups",type=int,nargs="*")
    opts=cli.parse_args()
    if opts.stage=="roster":roster()
    else:
        for group in opts.groups:acquire(group)
