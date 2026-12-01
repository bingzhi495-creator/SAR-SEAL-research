"""Associate previously emitted blind grid detections against time-bracketed historical tracks."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer
from shapely import from_wkb
from shapely.geometry import Point,shape

from scan import HERE,GROUPS,MODES,SETTINGS,read,write
sys.path.insert(0,str(HERE.parent/"north_atlantic_source_check"))
from time_brackets import civilian,info,positions,timestamp


def admitted(project,data,domains):
    from time_brackets import HERE as src
    root=data/src.name
    name,_,water,_,_=info(project,data)
    mesh=read(root/"instrument_cache"/name/"matched_local.geojson")["features"]
    tracks=defaultdict(lambda:defaultdict(set))
    for k,t,x,y in read(root/"historical_vertices.json"):tracks[k][timestamp(t)].add((x,y))
    known=read(root/"reported_types.json")["known"]
    transform=Transformer.from_crs(4326,3035,always_xy=True)
    reference=defaultdict(dict);accepted_civilian={}
    counts={}
    for f in mesh:
        prop=f["properties"];g=int(prop["index"])
        if g not in GROUPS:continue
        start,end=timestamp(prop["first_measured_utc"]),timestamp(prop["last_estimated_utc"])
        t=start+(end-start)/2
        pos=positions(tracks,t,30)
        broad=shape(f["geometry"]).intersection(water)
        n=0;h=0
        for k,p in pos.items():
            if not broad.covers(p):continue
            n+=1
            xy=np.asarray(transform.transform(p.x,p.y))
            if domains[g].covers(Point(*xy)):
                h+=1
                reference[k][g]=xy
                label=civilian(known.get(str(k),[]))
                if label:accepted_civilian[k]=label
        counts[str(g)]={"catalogue_eligible":n,"effective_sea_eligible":h}
    assert set(map(int,counts))==set(GROUPS)
    return dict(reference),counts,accepted_civilian


def run(project,data):
    sys.path.insert(0,str(project/"denmark_rd_blind_search"))
    from associate import associate
    root=data/HERE.name
    manifest=read(HERE/"blind.json")
    file=root/"blind.npz"
    assert hashlib.sha256(file.read_bytes()).hexdigest()==manifest["blind_file_sha256"] and not manifest["positions_used_in_scoring"]
    domains={g:from_wkb((root/f"domain_{g}.wkb").read_bytes()) for g in GROUPS}
    ref,counts,civil=admitted(project,data,domains)
    with np.load(file) as z:rows=z["rows"]
    report={}
    for ai,arm in enumerate(MODES):
        output={}
        for si,setting in enumerate(SETTINGS):
            chosen=rows[(rows[:,0]==ai) & (rows[:,1]==si)]
            a=chosen[:,[2,4,5]]
            assert len(a)==manifest["emissions"][arm][setting]
            assert all(domains[int(g)].covers(Point(x,y)) for g,x,y in a)
            assoc={}
            for radius in (120,200,240):
                selected,dist=associate(a,ref,radius)
                assoc[str(radius)]=dict(hits=len(selected),reference_without_match=len(ref)-len(selected),
                                        alarms_without_matched_track=len(a)-len(selected),
                                        distance_median_m=float(np.median(dist)) if dist else None)
            output[setting]=dict(emitted=len(a),within_radius_m=assoc)
        report[arm]=output
    write(HERE/"results.json",dict(effective_area_km2=manifest["area_km2"],groups=list(GROUPS),
        reference_contacts=counts,unique_evaluable_interpolated_tracks=len(ref),identified_five_type_reference_counts=dict(Counter(civil.values())),
        matched=report,whole_sea_precision=None,whole_sea_false_alarm_density=None,
        formal_confirmation_scored=False,blind_sha256=manifest["blind_file_sha256"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();run(a.project,a.data)
