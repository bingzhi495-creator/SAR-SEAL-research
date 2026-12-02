"""Score the locked two-domain Finnish outputs after all original grid commitments verify."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer
from shapely import from_wkb
from shapely.geometry import Point

from score_water import HERE,read,write
sys.path.insert(0,str(HERE.parent/"independent_public_coastal_pairs"))
from finland import at,load_day
from focused_fixed import eligible_facilities


def candidates_near(points,references,threshold):
    near=np.zeros(len(points),dtype=bool)
    for seen in references.values():
        for g,xy in seen.items():
            same=np.flatnonzero(points[:,0]==g)
            near[same] |= np.linalg.norm(points[same,1:]-xy,axis=1)<=threshold
    return near


def build_reference(data,domains):
    root=data/"independent_public_coastal_pairs"
    clocks,types,_=load_day(root)
    convert=Transformer.from_crs(4326,3035,always_xy=True).transform
    fixed_points=sorted(set((p.x,p.y) for _,p in eligible_facilities(root)))
    fixed=defaultdict(dict)
    by_setting={(c,w):defaultdict(dict) for c in clocks for w in (15,30)}
    for g,domain in domains.items():
        if domain.is_empty:continue
        source=(HERE.parent/"finnish_independent_sea/signal.json") if g==3 else HERE/f"signal_{g}.json"
        sig=read(source)
        t=np.mean([datetime.fromisoformat(sig[k]).timestamp() for k in ("first_utc","last_utc")])
        for i,point in enumerate(fixed_points):
            xy=np.asarray(convert(*point))
            if domain.covers(Point(*xy)):fixed[i][g]=xy
        for (clock,window),bucket in by_setting.items():
            for key,point in at(clocks[clock],t,window).items():
                xy=np.asarray(convert(*point))
                if domain.covers(Point(*xy)):bucket[key][g]=xy
    return by_setting,types,dict(fixed)


def trim(ref,groups):
    return {k:{g:p for g,p in sites.items() if g in groups} for k,sites in ref.items() if set(sites)&groups}


def run(project,data):
    sys.path.insert(0,str(project/"denmark_rd_blind_search"))
    from associate import associate
    locked=read(HERE/"blind.json")
    assert locked["scored_without_reference"]
    cache=data/HERE.name/"private";domains={}
    for s,r in locked["by_group"].items():
        g=int(s);raw=(cache/f"domain_{g}.wkb").read_bytes()
        assert sha256(raw).hexdigest()==r["domain_sha256"]
        domains[g]=from_wkb(raw)
    # Check both original arrays before loading any broadcast or facility positions.
    for scope,r in locked["cohorts"].items():
        assert sha256((cache/f"blind_{scope}.npz").read_bytes()).hexdigest()==r["blind_sha256"]
    settings,types,fac=build_reference(data,domains)
    out={}
    for scope,m in locked["cohorts"].items():
        groups=set(m["groups"])
        fixed=trim(fac,groups);results={};summary={}
        for (clock,window),refs in settings.items():
            tag=clock+"_"+str(window)
            adm=trim(refs,groups)
            civ={k:v for k,v in adm.items() if k in types}
            summary[tag]=dict(unique_broadcast_keys=len(adm),five_type_keys=len(civ),
                     civilian_distribution=dict(Counter(types[k] for k in civ)),fixed_sites=len(fixed),
                     broadcast_burst_contacts=sum(len(v) for v in adm.values()),
                     facility_burst_contacts=sum(len(v) for v in fixed.values()))
            table={}
            with np.load(cache/f"blind_{scope}.npz",allow_pickle=False) as archive:
                for name in archive.files:
                    points=archive[name][:,[0,2,3]]
                    arm,kind=name.split("__")
                    assert len(points)==m["reports"][arm]["detected"][kind]
                    metrics=[]
                    for r in (120,200,240):
                        ai,da=associate(points,adm,r)
                        ci,_=associate(points,civ,r)
                        fi,_=associate(points,fixed,r)
                        possible_vessel=candidates_near(points,adm,r)
                        possible_facility=candidates_near(points,fixed,r)
                        neither=~(possible_vessel|possible_facility)
                        metrics.append(dict(radius_m=r,broadcast_matches=len(ai),five_type_matches=len(ci),
                              facility_matches=len(fi),near_both_categories=int((possible_vessel&possible_facility).sum()),
                              near_neither_known_category=int(neither.sum()),
                              unmatched_to_any_broadcast=len(points)-len(ai),
                              median_broadcast_separation_m=float(np.median(da)) if da else None))
                    table[name]=dict(total_alarms=len(points),radii=metrics)
            results[tag]=table
        out[scope]=dict(summary=summary,results=results,area_km2=m["area_km2"])
    write(HERE/"results.json",dict(primary="full_bursts/receiver_30/sea_background_rd__source/240m",
          observed_passes=1,partial_group=0,cohorts=out,whole_sea_precision=None,whole_sea_false_alarm_density=None,
          identity_coverage="sparse contemporaneous public broadcasts and dated fixed facilities",
          final_engineering_test_scored=False))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();run(a.project,a.data)
