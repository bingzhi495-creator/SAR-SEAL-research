"""Independently aggregate the four filtered UTC windows and the two inter-source comparison times."""
import argparse
from datetime import datetime,timedelta
import json
from pathlib import Path
import numpy as np
from shapely.geometry import Point

from audit import HERE,classified,domains
from extract import DAYS,observed


def run(project,data):
    records=json.loads((HERE/"vms_results.json").read_bytes())["by_date"]
    windows=observed(project); polygons=domains(project,data)
    results={}
    for day in DAYS:
        times=windows[day]
        a,b,t=[(d-datetime.fromisoformat(day)).total_seconds() for d in times]
        z=np.load(data/HERE.name/(day+"_sample.npz"))
        d=records[day]["day_intake"]
        assert d["second_nonzero_rows"]==0 and np.all(z["utc"]%60==0) and t%60!=30
        lon,lat,sec,k= [z[f] for f in ("lon","lat","utc","token")]
        roles=np.array([classified(v) for v in z["role"]])
        for dom,poly in polygons[day].items():
            covered=np.array([poly.covers(Point(x,y)) for x,y in zip(lon,lat)])
            recorded=records[day]["by_area"][dom]
            for cat, item in recorded.items():
                applicable=(roles!="other_unclassified") if cat=="all_recognized_civilian" else (roles==cat)
                direct=applicable&covered&(a<=sec)&(sec<=b)
                assert item["observed_rows_during_product_utc"]==int(direct.sum())
                assert item["unique_platforms"]["observed_during_product_utc"]==len(set(k[direct])-{""})
                # Intersect the sets that have their last valid report before and first after the midpoint.
                use=np.flatnonzero(applicable & (k!=""))
                points_by_keytime={}
                for i in use:
                    points_by_keytime.setdefault((k[i],sec[i]),set()).add((lon[i],lat[i]))
                ambiguous={kt for kt,pts in points_by_keytime.items() if len(pts)>1}
                assert item["conflicting_same_time_positions"]==len(ambiguous)
                use=np.array([i for i in use if (k[i],sec[i]) not in ambiguous],dtype=int)
                before={}; after={}
                for i in use[np.argsort(sec[use],kind="stable")]:
                    if sec[i]<t:before[k[i]]=i
                    if sec[i]>t:after.setdefault(k[i],i)
                for w in (30,300,1800,3900):
                    one={name for name,i in before.items() if covered[i] and t-sec[i]<=w}
                    two={name for name,i in after.items() if covered[i] and sec[i]-t<=w}
                    assert len(one&two)==item["unique_platforms"][f"bracket_{w}s_each_side"]
        results[day]=dict(valid_day_positions=d["valid_timed_position_rows"],all_day_measured_timestamps_on_integer_minute=True,
            seconds_offset_midpoint_within_minute=t%60,
            two_distinct_whole_minutes_can_both_satisfy_30s=False,
            whole_minute_inside_nominal_acquisition=bool(np.ceil(a/60)*60<=b))
    cross=json.loads((HERE/"crosscheck.json").read_bytes())
    assert cross["source_report_ends"]==2 and cross["original_AIS_norwegian_water"]==4
    independent=[]
    for index,row in enumerate(cross["endpoint_aggregates"]):
        t=windows[DAY_2024][2]+timedelta(seconds=(-1 if index==0 else 1)*row["elapsing_seconds_from_product_midpoint"])
        prefix=data/HERE.name
        small=json.loads((prefix/f"external_ais_short_{index}.json").read_bytes())
        broad=json.loads((prefix/f"external_ais_region_{index}.json").read_bytes())
        candidates={}
        for key,rep,x,y in broad+small:
            q=datetime.fromisoformat(rep.rstrip("Z"))
            if abs((q-t).total_seconds())<=30:
                candidates.setdefault(key,set()).add(q)
        cnt=sum(min(ts)<=t<=max(ts) for ts in candidates.values())
        assert cnt==row["AIS_tracks_time_supported_within_query"]
        assert not small and len(broad)>0 and row["neighbor_count_500m"]==0
        independent.append(dict(time_supported_regional_keys=cnt,reported_vertices_in_local_4km_rectangle=0))
    output=dict(independent_source_date_water_mask_role_combinations=24,all_96_bracket_counts_exact=True,
        timestamps=results,same_time_regional_service_positive_control=independent,
        basis="Public archive measurement times; non-exhaustive civil reference only.")
    (HERE/"verification.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")


DAY_2024="2024-03-11"
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();run(a.project,a.data)
