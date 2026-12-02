"""Match the frozen two-head model alerts using the independently rebuilt reference sets."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from shapely import from_wkb

from scan_hierarchy import HERE,read,write


def reference(region,scope,groups,project,data):
    if region=="norway":
        sys.path.insert(0,str(HERE.parent/"norway_focused_cnn"))
        from extended_reference import fetch
        tracks,_,_=fetch(project,data)
        return {"all_broadcasts":tracks},{"all_broadcasts":{"unconfirmed":len(tracks)}}
    sys.path.insert(0,str(HERE.parent/"finnish_full_water"))
    from match_water import build_reference,trim
    root=data/"finnish_full_water/private"
    domains={g:from_wkb((root/f"domain_{g}.wkb").read_bytes()) for g in groups}
    settings,types,fixed=build_reference(data,domains)
    out={};counts={}
    for (clock,window),rows in settings.items():
        tag=f"{clock}_{window}"
        out[tag+"/all_broadcasts"]=rows
        out[tag+"/five_types"]={key:v for key,v in rows.items() if key in types}
        for k,val in out.items():
            if k.startswith(tag):counts[k]=dict(Counter(types.get(i,"unconfirmed") for i in val))
    out["known_fixed_sites"]=fixed
    counts["known_fixed_sites"]={"fixed":len(fixed)}
    return out,counts


def run(project,data,region):
    sys.path.insert(0,str(project/"denmark_rd_blind_search"))
    from associate import associate
    blind=read(HERE/f"{region}_blind.json")
    assert blind["trained_only_on_earlier_focused"] and not blind["reference_read_in_scan"]
    results={}
    for s,m in blind["cohorts"].items():
        file=data/HERE.name/f"{region}_{s}.npz"
        assert sha256(file.read_bytes()).hexdigest()==m["file_sha256"]
        tracks,counts=reference(region,s,m["groups"],project,data)
        search={}
        with np.load(file,allow_pickle=False) as arrays:
            for method in arrays.files:
                points=arrays[method][:,[0,2,3]]
                name,setting=method.split("__")
                assert len(points)==m["reports"][name]["detected"][setting]
                entries={}
                for e,ref in tracks.items():
                    hits={}
                    for r in (120,200,240):
                        used,_=associate(points,ref,r)
                        hits[str(r)]=len(used)
                    entries[e]=dict(reference_count=len(ref),hits_by_radius_m=hits)
                search[method]=dict(alarms=len(points),matching=entries)
        results[s]=dict(exposure_km2=m["area_km2"],size=m["caps"],reference_breakdown=counts,search=search)
    write(HERE/f"{region}_results.json",dict(cohorts=results,whole_sea_precision=None,
          whole_sea_false_alarm_rate=None,opened_final_confirmations=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    p.add_argument("region",choices=("norway","finland"));a=p.parse_args();run(a.project,a.data,a.region)
