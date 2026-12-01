"""Query the public historical AIS catalogue on the measured search area including outer burst edges."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer
import shapely
from shapely.geometry import Point
from shapely.ops import transform, unary_union

from assess import admitted
from scan import HERE, GROUPS, MODES, SETTINGS, read, write
from time_brackets import info, positions, timestamp, read_vertices


def fetch(project, data):
    name, _, _, t0, t1 = info(project, data)
    local = data / HERE.name
    region = {g:shapely.from_wkb((local/f"domain_{g}.wkb").read_bytes()) for g in GROUPS}
    to_wgs = Transformer.from_crs(3035,4326,always_xy=True).transform
    to_grid = Transformer.from_crs(4326,3035,always_xy=True).transform
    entire = unary_union(list(region.values()))
    query = transform(to_wgs, entire.buffer(4000)).envelope
    req = local/"full_audited_water_reference"
    req.mkdir(exist_ok=True)
    rows = read_vertices(req,name,query,t0,t1)
    series = defaultdict(lambda:defaultdict(set))
    for key, t, lon, lat in rows:
        series[key][timestamp(t)].add((lon,lat))
    archive = data/"north_atlantic_source_check"
    features = read(archive/"instrument_cache"/name/"matched_local.geojson")["features"]
    contacts = defaultdict(dict)
    for f in features:
        p = f["properties"]
        g=int(p["index"])
        if g not in GROUPS:continue
        a,b=timestamp(p["first_measured_utc"]),timestamp(p["last_estimated_utc"])
        for key, pt in positions(series, a+(b-a)/2, 30).items():
            xy=np.array(to_grid(pt.x,pt.y))
            if region[g].covers(Point(*xy)):
                contacts[key][g]=xy
    return dict(contacts),region,dict(vertices=len(rows),distinct_keys=len(series),
             timestamp_conflicts=sum(len(ps)>1 for s in series.values() for ps in s.values()),
             query_buffer_m=4000,query_encloses_all_core_cells=query.covers(transform(to_wgs,entire)))


def run(project,data):
    sys.path.insert(0,str(project/"denmark_rd_blind_search"))
    from associate import associate
    ref,domains,request=fetch(project,data)
    old,_,_=admitted(project,data,domains)
    pairs = {(k,g) for k,positions in ref.items() for g in positions}
    oldpairs = {(k,g) for k,positions in old.items() for g in positions}
    near=max((np.linalg.norm(ref[k][g]-old[k][g]) for k,g in pairs&oldpairs),default=0.0)
    alarmsets={}
    with np.load(data/HERE.name/"blind.npz") as z:
        rows=z["rows"]
        for ai,a in enumerate(MODES):
            for si,s in enumerate(SETTINGS):
                alarmsets[a+"/"+s]=rows[(rows[:,0]==ai)&(rows[:,1]==si)][:,[2,4,5]]
    with np.load(data/"norway_rd_search/private/blind_positions.npz") as z:
        alarmsets.update({"classical/"+k:z[k] for k in z.files})
    stats={}
    for label, candidates in alarmsets.items():
        counts={}
        for radius in (120,200,240):
            cols,_=associate(candidates,ref,radius)
            counts[str(radius)]=len(cols)
        stats[label]=dict(total=len(candidates), matches_by_radius_m=counts)
    area=unary_union(list(domains.values())).area/1e6
    write(HERE/"extended_reference.json",dict(full_exposure_km2=area,
         public_request=request,historical_contact_window_s_each_side=30,
         initial_known_keys=len(old),requeried_keys_in_search=len(ref),
         initial_contacts=len(oldpairs),requeried_contacts=len(pairs),
         added_contacts=len(pairs-oldpairs),lost_contacts=len(oldpairs-pairs),
         maximum_difference_for_shared_contact_m=near,
         per_burst_contacts={str(g):sum(g in positions for positions in ref.values()) for g in GROUPS},
         matches=stats,whole_sea_reference_complete=False,
         true_precision=None,true_false_alarm_rate=None))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    args=p.parse_args();run(args.project,args.data)
