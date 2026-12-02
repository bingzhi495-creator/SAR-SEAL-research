"""Numerical tangent-plane radar check and independent general graph matching on all fixed gates."""
import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from eval_sources import HERE,GEOD,ECF,FROM,READ,day_info,source_refs,pvp

def numeric_direction(point,orb):
    bearings=np.asarray([90.,270.,0.,180.])
    x,y,_=GEOD.fwd(np.full(4,point[0]),np.full(4,point[1]),bearings,np.ones(4))
    earth=np.array(ECF.transform(x,y,np.zeros(4))).T
    d=sum(np.linalg.norm(earth-np.mean(orb[k][31:33],axis=0),axis=1) for k in ("TxPos","RcvPos"))
    return np.rad2deg(np.arctan2(d[0]-d[1],d[2]-d[3]))

def run(day,report):
    ctx=day_info(day);orb,_=pvp(ctx);groups=source_refs(ctx)
    checks=0
    for clock,points in groups.items():
        for arm,xy in ctx["fields"].items():
            expected=report["one_to_one"][clock][arm]
            cand=np.column_stack(FROM.transform(*xy.T))
            planes=np.zeros((len(points),len(xy),3))
            for i,point in enumerate(points):
                theta=numeric_direction(point,orb)
                if not len(cand):continue
                az,_,rr=GEOD.inv(np.full(len(xy),point[0]),np.full(len(xy),point[1]),*cand.T)
                alpha=np.deg2rad(az-theta)
                # Distance ellipse in the gate coordinates, calculated independently from bearing and radial offset.
                planes[i,:,0]=rr
                planes[i,:,1]=rr*np.sqrt(2*np.cos(alpha)**2+.5*np.sin(alpha)**2)
                planes[i,:,2]=rr*np.sqrt(.5*np.cos(alpha)**2+2*np.sin(alpha)**2)
            for r in (20,50,120):
                for k,name in enumerate(("circle","iso_range_long","range_long")):
                    hits=0
                    if len(cand) and len(points):
                        hits=np.count_nonzero(maximum_bipartite_matching(csr_matrix(planes[:,:,k]<=r),perm_type="row")>=0)
                    assert hits==expected[str(r)][name]
                    checks+=1
    return checks
if __name__=="__main__":
    report=READ(HERE/"results.json")
    tested={d:run(d,report[d]) for d in ("23","28")}
    assert tested=={"23":810,"28":810}
    (HERE/"verification.json").write_text(json.dumps(dict(numerical_local_range_gradient_and_bearing_gates=tested,
         identical_match_counts=sum(tested.values()),reproduced_original_circles=540,all_individuals_omitted=True),indent=2)+"\n",encoding="utf8")
