"""Attribute uniquely matched ship losses to pairing, suppression or the lock."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from fusion import RD_CUT, SAR_CUT, merge
from study_fusion import HERE, LATE, SCOPES, audit, original, read_frame, save, two_dates


def identities(rows, origin, events, exclude_known, project):
    if not len(rows):
        return set()
    xyz=audit.inverse_utm(audit.points(rows,origin))
    ref=np.asarray([p for _,p in events])
    dist,index=cKDTree(ref).query(xyz,k=2)
    ship=np.array([role=="ship" for role,_ in events])
    select=(dist[:,0]<=120.)&(dist[:,1]>200.)&ship[index[:,0]]
    if exclude_known:
        select &= ~two_dates(project,xyz)
    return set(index[select,0])


def run(data,project):
    lock=audit.read(HERE/"lock.json")
    late=audit.read(HERE/"results.json")["scopes"]
    report={}
    for scope,(area,quota) in SCOPES.items():
        stage={}
        for day in LATE:
            f=read_frame(data,project,day,scope)
            rd,sar=f.rows["rd"],f.rows["focus"]
            intermediate=merge(rd,sar,day,suppress_union=False).rows
            union=f.rows["union"]
            orig=np.vstack((rd[rd[:,0]>=RD_CUT],sar[sar[:,0]>=SAR_CUT]))
            origin=audit.origin(data,day,original(data,day,"full"))
            events=f.scenes["rd"].events
            source_count=len(f.scenes["rd"].ship_ids)
            outputs={}
            for name,known in (("union",False),("catalogue_union",True)):
                item=lock["locked"][name]["cal_recall80"]
                assert item["strength"]==0.
                fixed=item["point"]["threshold"]
                rd0=identities(rd[rd[:,0]>=RD_CUT],origin,events,known,project)
                sar0=identities(sar[sar[:,0]>=SAR_CUT],origin,events,known,project)
                collections=[orig,intermediate[intermediate[:,0]>=0.],union[union[:,0]>=0.],union[union[:,0]>=fixed]]
                ref=[identities(r,origin,events,known,project) for r in collections]
                assert ref[0]==rd0 | sar0 and ref[0]>=ref[1]>=ref[2]
                outputs[name]=dict(rd_unique=len(rd0),focus_unique=len(sar0),
                     focus_complement=len(sar0-rd0),rd_complement=len(rd0-sar0),
                     raw_union_unique=len(ref[0]),pooled_before_nms_unique=len(ref[1]),
                     after_common_nms_at_source_cutoff=len(ref[2]),actual_locked_unique=len(ref[3]),
                     lost_at_pair_position=len(ref[0]-ref[1]),
                     lost_at_nms=len(ref[1]-ref[2]),
                     lost_at_final_cutoff=len(ref[2]-ref[3]),added_at_final_cutoff=len(ref[3]-ref[2]),
                     aggregate_frozen_margin_threshold=fixed)
            stage[day]=dict(known_ships=source_count,methods=outputs)
        assert sum(row["known_ships"] for row in stage.values())==quota
        count_fields=("rd_unique","focus_unique","focus_complement","rd_complement","raw_union_unique",
                      "pooled_before_nms_unique","after_common_nms_at_source_cutoff","actual_locked_unique",
                      "lost_at_pair_position","lost_at_nms","lost_at_final_cutoff","added_at_final_cutoff")
        combined={key:{field:sum(r["methods"][key][field] for r in stage.values()) for field in count_fields}
                  for key in ("union","catalogue_union")}
        for key,m in combined.items():
            assert m["actual_locked_unique"]==late[scope]["methods"][key]["unique120"]["cal_recall80"]
        report[scope]=dict(ships=quota,area_km2=area,by_day=stage,combined=combined)
    save(HERE/"stage_attribution.json",dict(scopes=report, preserves_baseline_representatives_and_scores=True,
         uses_late_truth_for_diagnosis_only=True, formal_confirmation_scored=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    a=p.parse_args()
    run(a.data,a.project)