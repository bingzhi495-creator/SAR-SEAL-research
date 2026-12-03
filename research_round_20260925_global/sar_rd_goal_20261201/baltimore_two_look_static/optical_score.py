"""Associate locked radar proposals with independent static optical anchors."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import shapely
from shapely.geometry import Polygon

HERE=Path(__file__).resolve().parent
RADII=(20.,50.,120.,240.)
CONSENSUS=60.
KEEP_ROLES=("bridge_structure","bridge_wreck")


def ordered_match(dist,active,radius):
    n,m=dist.shape
    if n==0:
        return []
    edges=(dist<=radius)&active[None]
    c=np.full((n,m+n),2.*(n+1))
    c[:,m:]=n+1
    c[:,:m]=np.where(edges,dist/radius,2.*(n+1))
    i,j=linear_sum_assignment(c)
    got=sorted(zip(i[j<m].tolist(),j[j<m].tolist()))
    if m:
        shadow=maximum_bipartite_matching(csr_matrix(edges),perm_type="column")
        assert len(got)==int(np.count_nonzero(shadow>=0))
    return got


def summarize(calls, hull, others, mixed, core_tree):
    active=~shapely.intersects_xy(mixed,*calls[:,1:].T)
    points=[("hull",hull)] if hull is not None else []
    points+=others
    supported=[]; exposed={}
    for name,xy in points:
        d=float(core_tree.query(xy)[0])
        exposed[name]={"distance_to_measured_grid_m":d,"admitted":bool(d<=24.)}
        if d<=24.:
            supported.append((name,xy))
    xy=np.asarray([v for _,v in supported]).reshape((-1,2))
    d=np.linalg.norm(xy[:,None]-calls[None,:,1:],axis=-1)
    ranks={}
    for i,(k,_) in enumerate(supported):
        ranks[k]={}
        for r in RADII:
            inside=np.flatnonzero(active & (d[i]<=r))
            ranks[k][int(r)]=int(inside[0]+1) if len(inside) else None
        d_no_mixed=d[i,active]
        ranks[k]["nearest_distance_m"]=float(d_no_mixed.min()) if len(d_no_mixed) else None
    limits={"top5":min(5,len(calls)),"top20":min(20,len(calls)),"z4":int((calls[:,0]>=4.).sum())}
    values={}
    for mode,k in limits.items():
        values[mode]=dict(emitted=k,ambiguous_contact=int((~active[:k]).sum()),matching={})
        for r in RADII:
            m=ordered_match(d[:,:k],active[:k],r)
            values[mode]["matching"][int(r)]={"hull_anchored":bool(any(supported[i][0]=="hull" for i,_ in m)),
                                             "bridge_anchored":int(sum(supported[i][0]!="hull" for i,_ in m))}
    return dict(anchor_support=exposed,earliest_independent_proximity_ranks=ranks,working_points=values)


def run(project,archive,lock,chart,other,out):
    sys.path.insert(0,str(project/"tools_local"))
    from pyproj import Transformer

    data=json.loads(lock.read_bytes())
    assert data["no_optical_pixels_or_reference_read"] and not data["formal_confirmation_scored"]
    assert sha256(archive.read_bytes()).hexdigest()==data["ranks_sha256"]
    opt=json.loads(chart.read_bytes())
    second=json.loads(other.read_bytes())
    first,=[f for f in opt["features"] if f["category"]=="stationary_hull"]
    reference=np.array(first["anchor"]["utm18n_east_north_m"])
    pos=Transformer.from_crs(4326,32618,always_xy=True)
    counterpart=np.asarray(pos.transform(second["longitude_deg"],second["latitude_deg"]))
    gap=float(np.linalg.norm(reference-counterpart))
    both=(reference+counterpart)/2. if gap<=CONSENSUS else None
    wreck=[(f["id"],np.asarray(f["anchor"]["utm18n_east_north_m"])) for f in opt["features"] if f["category"] in KEEP_ROLES]
    uncertain,=[f for f in opt["features"] if f["category"]=="mixed_hull_and_structure"]
    mixed=Polygon([v["utm18n_east_north_m"] for v in uncertain["polygon_vertices"]])
    assert mixed.is_valid and len(wreck)>0
    by_arm={}
    with np.load(archive,allow_pickle=False) as material:
        visible=cKDTree(material["core"])
        for name in data["different_view_checks"]:
            rows=material[name]
            assert len(rows)==data["different_view_checks"][name]["candidates"]
            by_arm[name]=dict(consensus=summarize(rows,both,wreck,mixed,visible),
                              reader_a=summarize(rows,reference,wreck,mixed,visible),
                              reader_b=summarize(rows,counterpart,wreck,mixed,visible))
    record=dict(
        candidate_lock_verified=True,reader_separation_m=gap,
        consensus_ceiling_m=CONSENSUS,consensus_formed=bool(both is not None),
        fixed_structure_anchors_available=len(wreck),mixed_polygons_not_as_truth=1,
        branches=by_arm,no_water_negative_labels=True,shared_radar_optical_full_census=False,
        references_are_stationary_incident_only=True,
        radar_lock_sha256=sha256(lock.read_bytes()).hexdigest(),formal_confirmation_scored=False)
    out.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,required=True)
    parser.add_argument("--ranks",type=Path,required=True)
    parser.add_argument("--chart",type=Path,required=True)
    parser.add_argument("--second",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=HERE/"optical_comparison.json")
    a=parser.parse_args()
    run(a.project,a.ranks,HERE/"radar_lock.json",a.chart,a.second,a.out)

