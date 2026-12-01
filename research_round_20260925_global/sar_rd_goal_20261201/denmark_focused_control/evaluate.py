"""One-to-one measured-GRD candidate association with time-interpolated civic reference positions."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
from reference import Grid

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
LOCAL=OUT/"private"
sys.path.insert(0,str(ROOT))
from score_ground import mark_scene,xyz


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def identities(calls,truth):
    order=sorted(calls,key=lambda v:-v[0])
    points=np.array([p for _,p,_ in order]).reshape(-1,3)
    tree=cKDTree(points)
    suppress={}
    for i,j in tree.query_pairs(75,output_type="ndarray"):
        if order[i][2]!=order[j][2]:
            first,second=sorted((int(i),int(j)))
            suppress.setdefault(first,[]).append(second)
    graph=tree.sparse_distance_matrix(cKDTree([p for _,p in truth]),200,output_type="coo_matrix")
    available={}
    for i,j,dist in zip(graph.row,graph.col,graph.data):
        available.setdefault(i,[]).append((dist,j))
    removed,hit=set(),set()
    counts=Counter()
    for i in range(len(order)):
        if i in removed:
            continue
        removed.update(suppress.get(i,[]))
        near=available.get(i,[])
        selected=next((j for _,j in sorted(near) if j not in hit),None)
        if selected is not None:
            hit.add(selected)
            counts["tp"]+=1
        else:
            counts["duplicate" if near else "unmatched"]+=1
    return hit,counts


def run():
    grid=Grid(LOCAL/"annotation.xml")
    records=load(LOCAL/"calls.json")
    ll=grid.forward(np.array([[y,x] for _,y,x,_ in records]))
    if not np.isfinite(ll).all():
        raise ValueError("Candidate centres outside ground grid")
    calls=[(s,xyz(lat,lon),k) for (s,_,_,k),(lon,lat,_) in zip(records,ll)]
    cuts=load(OUT/"scan.json")["cuts"]
    result={}
    for window in (30,60):
        ref=load(LOCAL/f"anonymous_{window}.json")
        roles=[r[0] for r in ref]
        truth=[("ship",xyz(lat,lon)) for _,(lon,lat) in ref]
        result[str(window)]={}
        for name,cut in cuts.items():
            selected=[c for c in calls if c[0]>=cut]
            labels,removed=mark_scene(truth,selected)
            quantities=Counter(v for _,v in labels)
            # Ground-truth identities stay local; the independent identity replay must match all counts.
            hit,check=identities(selected,truth)
            if quantities!=check or len(hit)!=quantities["tp"]:
                raise ValueError("Independent association disagrees")
            result[str(window)][name]=dict(known_civil_references=len(truth),matched=len(hit),
                conditional_recall=len(hit)/len(truth) if truth else None,
                matched_by_civil_class=dict(Counter(roles[i] for i in hit)),all_calls_after_cross_chart_merge=len(labels),
                cross_chart_merged=removed,extra_near_known_ship=quantities["duplicate"],
                unassociated_unknown=quantities["unmatched"],precision=None,true_false_density=None)
    (OUT/"result.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
