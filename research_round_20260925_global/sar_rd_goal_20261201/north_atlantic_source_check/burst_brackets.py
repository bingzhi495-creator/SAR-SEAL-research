"""Check time-matched historical track vertices against independently admitted burst footprints."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from shapely.geometry import shape

from time_brackets import HERE, info, positions, timestamp, write


def main(project,data):
    cache=data/HERE.name
    name,geom,water,t0,t1=info(project,data)
    features=json.loads((cache/"instrument_cache"/name/"matched_local.geojson").read_bytes())["features"]
    assert len(features)==36
    rows=json.loads((cache/"historical_vertices.json").read_bytes())
    tracks=defaultdict(lambda:defaultdict(set))
    for k,t,x,y in rows:tracks[k][timestamp(t)].add((x,y))
    by_group={}
    unique={limit:set() for limit in (15,30,60,120)}
    control=Counter()
    for f in features:
        props=f["properties"]
        start=timestamp(props["first_measured_utc"])
        end=timestamp(props["last_estimated_utc"])
        mid=start+(end-start)/2
        assert t0 <= start < end <= t1.replace(microsecond=999999)
        burst=shape(f["geometry"])
        valid=burst.intersection(water)
        swath=str(props["swath"])
        for limit in unique:
            pos=positions(tracks,mid,limit)
            full={k for k,p in pos.items() if burst.covers(p) and geom.covers(p)}
            inside={k for k in full if valid.covers(pos[k])}
            unique[limit].update(inside)
            if limit==30:
                control[swath+"_burst_instances"]+=1
                control[swath+"_ship_burst_contacts"]+=len(inside)
                control[swath+"_bursts_with_support"]+=int(bool(inside))
                by_group[int(props["index"])]=dict(catalog_water_km2=props["norwegian_water_km2"],eligible_keys=len(inside))
    largest=max(by_group,key=lambda k:by_group[k]["catalog_water_km2"])
    output=dict(verified_bursts=len(features),area_selected_group=largest,
                area_selected_report=by_group[largest],all_bursts_unique={str(w):len(k) for w,k in unique.items()},
                totals_30sec=dict(control),groups_with_30sec_reference=[i for i,s in by_group.items() if s["eligible_keys"]>0],
                native_valid_footprint_checked=False,ship_type_verified=False,scored_detections=0)
    write(HERE/"burst_brackets.json",output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();main(a.project,a.data)
