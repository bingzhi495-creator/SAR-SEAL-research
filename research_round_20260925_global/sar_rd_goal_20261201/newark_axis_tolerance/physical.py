"""Fixed unlabelled observation-geometry checks and water-texture correlation."""
import json
import sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from eval_sources import HERE,BASE,E,GEOD,GEOG,ECF,FROM,TO,C,day_info,pvp,directions
sys.path.insert(0,str(E/"denmark_rd_blind_search"))
from search import ring_sum,score_grid

def move(ll,bearing,meter):
    x,y,_=GEOD.fwd(*np.asarray(ll).T,np.asarray(bearing),np.full(len(ll),meter))
    return np.column_stack((x,y))

def slopes(ll,p,az,sign):
    """Average path and slow-time slope for a ground point, differenced at +/- 1 m."""
    lag=p["TxTime"]-p["TxTime"].mean()
    carrier=np.median((p["FX1"]+p["FX2"])/2)
    def data(x):
        xyz=np.array(ECF.transform(*x.T,np.zeros(len(x)))).T
        path=sum(np.linalg.norm(xyz[:,None]-p[k][None],axis=2) for k in ("TxPos","RcvPos"))
        relative=path-path[:,31:32]
        return path.mean(axis=1)/2,sign*carrier/C*(relative@lag)/(lag@lag)
    plus=data(move(ll,az,1.));minus=data(move(ll,az+180,1.))
    return tuple((a-b)/2 for a,b in zip(plus,minus))

def run_one(day):
    ctx=day_info(day);p,sign=pvp(ctx)
    with np.load(BASE/ctx["search"]/"water_domain.npz") as w:
        mask=w["scoreable"];wet=w["water"];xy=np.stack([w["center_x"],w["center_y"]],axis=-1)[mask]
    lon,lat=FROM.transform(*xy.T);ll=np.column_stack((lon,lat))
    e,n=directions(ll,p).T
    angle=np.degrees(np.arctan2(e,n))
    probes=np.linspace(0,len(ll)-1,32,dtype=int)
    r,fr=slopes(ll[probes],p,angle[probes],sign)
    cross,ft=slopes(ll[probes],p,angle[probes]+90,sign)
    assert np.min(r)>.1 and np.max(abs(cross))<.0001
    spacing=ctx["plane"]["doppler_spacing_hz"]
    margin=dict(static_probe_cells=len(probes),range_gradient_m_per_m=list(np.quantile(r,[0.,.5,1.])),
           absolute_iso_range_gradient_max_m_per_m=float(np.max(np.abs(cross))),
           equal_range_doppler_hz_per_m_median=float(np.median(abs(ft))),range_direction_doppler_hz_per_m_median=float(np.median(abs(fr))),
           local_distance_for_one_doppler_sample_along_iso_range_m=list(np.quantile(spacing/abs(ft),[0.,.5,1.])),
           local_distance_for_one_relative_range_sample_along_range_m=list(np.quantile(ctx["plane"]["relative_range_spacing_m"]/r,[0.,.5,1.])))
    counts=ring_sum(wet.astype("i4"))
    with np.load(BASE/ctx["search"]/"plane_cache.npz") as z:
        val={k:score_grid(z[k],wet,mask,counts)[mask] for k in ("rd","focused")}
    tree=cKDTree(xy);out={}
    for lag in (48,96,192):
        indices=[];achieved=[];errors=[]
        for step in (0,180,90,270):
            dest=move(ll,angle+step,lag)
            xx,yy=TO.transform(*dest.T)
            offset,ids=tree.query(np.column_stack([xx,yy]),k=1)
            errors.append(offset);indices.append(ids)
            achieved.append(GEOD.inv(*ll.T,*ll[ids].T)[2])
        good=np.max(errors,axis=0)<=18
        assert np.all(np.asarray(indices)[:,good]!=np.flatnonzero(good))
        branch=dict(common_centers=int(good.sum()),radius_m=lag,
            mean_actual_pair_range_m=float(np.mean(np.asarray(achieved[:2])[:,good])),
            mean_actual_pair_iso_range_m=float(np.mean(np.asarray(achieved[2:])[:,good])))
        for k,q in val.items():
            base=np.tile(q[good],2)
            a=spearmanr(base,np.concatenate([q[v[good]] for v in indices[:2]])).statistic
            b=spearmanr(base,np.concatenate([q[v[good]] for v in indices[2:]])).statistic
            branch[k]=dict(along_range=float(a),along_iso_range=float(b),difference_iso_minus_range=float(b-a))
        out[str(lag)]=branch
    return dict(geometry=margin,water_texture=out)

if __name__=="__main__":
    (HERE/"physical.json").write_text(json.dumps({d:run_one(d) for d in ("23","28")},indent=2,allow_nan=False)+"\n",encoding="utf8")
