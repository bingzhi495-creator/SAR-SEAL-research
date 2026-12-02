"""Use the original sealed locations, with equal-area range, iso-range, and circular evaluation gates."""
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from shapely.geometry import Polygon

from eval_sources import HERE,PUB,DAYS,GEOD,FROM,TO,READ,day_info,source_refs,pvp,directions
GATES=(20,50,120)
SQ=np.sqrt(2.)
SHAPES={"circle":(1.,1.),"iso_range_long":(1/SQ,SQ),"range_long":(SQ,1/SQ)}

def coordinates(refs,alarms,axis):
    if len(refs)*len(alarms)==0:
        empty=np.zeros((len(refs),len(alarms)))
        return empty,empty,empty
    loc=np.column_stack(FROM.transform(*alarms.T))
    rp=np.repeat(refs,len(alarms),axis=0);ap=np.tile(loc,(len(refs),1))
    az,_,d=GEOD.inv(*rp.T,*ap.T);az=np.deg2rad(az)
    dist=d.reshape(len(refs),len(alarms))
    delta=np.stack([d*np.sin(az),d*np.cos(az)],axis=-1).reshape(len(refs),len(alarms),2)
    radial=(delta*axis[:,None]).sum(axis=-1)
    tangent=(delta*np.column_stack((axis[:,1],-axis[:,0]))[:,None]).sum(axis=-1)
    assert np.allclose(np.hypot(radial,tangent),dist,atol=1.e-9,rtol=1.e-12)
    return radial,tangent,dist

def maxmatch(d,limit):
    if not d.size:return 0
    edge=d<=limit
    first=maximum_bipartite_matching(csr_matrix(edge),perm_type="column")
    n=int(np.count_nonzero(first>=0))
    r,c=linear_sum_assignment(np.where(edge,d,(min(d.shape)+1)*(limit+1)))
    assert n==np.count_nonzero(edge[r,c])
    return n

def area(refs,axis,r,shape,env):
    if len(refs)==0:return None
    theta=np.arange(256)*2*np.pi/256
    limits=SHAPES[shape]
    areas=[];fractions=[]
    for pt,unit in zip(refs,axis):
        en=(unit[:,None]*limits[0]*np.cos(theta)+np.array([unit[1],-unit[0]])[:,None]*limits[1]*np.sin(theta))*r
        bearing=np.rad2deg(np.arctan2(*en));distance=np.hypot(*en)
        x,y,_=GEOD.fwd(np.full(len(theta),pt[0]),np.full(len(theta),pt[1]),bearing,distance)
        region=Polygon(np.column_stack(TO.transform(x,y)))
        a=region.intersection(env).area
        areas.append(a);fractions.append(a/region.area)
    return dict(mean_observable_m2=float(np.mean(areas)),mean_fraction=float(np.mean(fractions)),
                smallest_observable_fraction=float(min(fractions)))

def run_one(day):
    ctx=day_info(day);p,_=pvp(ctx)
    pop=source_refs(ctx)
    old=READ(PUB/"newark_january_complete/results.json")["short_aperture_matches"] if day=="23" else READ(PUB/ctx["search"]/"results.json")["matched_one_to_one"]
    details={};exposures={};comparisons=0
    for case,ref in pop.items():
        vec=directions(ref,p);dct={}
        exposures[case]={str(r):{s:area(ref,vec,r,s,ctx["wetplane"]) for s in SHAPES} for r in GATES}
        for arm,alarms in ctx["fields"].items():
            radial,tangent,dist=coordinates(ref,alarms,vec)
            dct[arm]={}
            for radius in GATES:
                row={}
                for s,(ra,ta) in SHAPES.items():
                    d=dist if s=="circle" else np.hypot(radial/ra,tangent/ta)
                    row[s]=maxmatch(d,radius)
                dct[arm][str(radius)]=row
                assert row["circle"]==old[case][arm][str(radius)]
                comparisons+=1
        details[case]=dct
    assert comparisons==270
    return dict(original_alarm_hash=DAYS[day][-1],eligible_references={k:len(q) for k,q in pop.items()},
        original_circle_entries_reproduced=comparisons,original_alarm_counts={k:len(v) for k,v in ctx["fields"].items()},
        support_area_per_reference_gate=exposures,one_to_one=details)

if __name__=="__main__":
    report={day:run_one(day) for day in ("23","28")}
    (HERE/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
