"""Lock a single deployable coastal offset on two original July spatial calibration folds."""
from collections import Counter
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import box
from shapely.ops import transform

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ["SAR_RD_RESEARCH_ROOT"])
DATA=Path(os.environ["SAR_RD_DATA_ROOT"])
CACHE=DATA/HERE.name
SOURCE=HERE.parent/"paired_dense_teacher"
sys.path.insert(0,str(HERE.parent/"coastal_scope_density"))
from shorelines import shapefile,mask_from_reader,TO_DEGREES,scan,point_classes
sys.path.insert(0,str(HERE.parent/"dense_polar_channels"))
from train_scan import retained,split,adapt
sys.path.insert(0,str(ROOT/"multidate_dense_control"))
from assess import reference_sets
EARLY=("20200719","20200724");LATE=("20200824","20200910")
NAMES=("tp","explicit_nonship","duplicate","unmatched","ignored")
REGIONS=("offshore","nearshore","map_land")
STEPS=(0.,-.25,.25,-.5,.5,-1.,1.)
POLICIES=("strict","recall80")

def read(path):return json.loads(path.read_bytes())
def put(name,x):(HERE/name).write_text(json.dumps(x,indent=2,allow_nan=False)+"\n",encoding="utf8")

def reference_xy(events,forward):
    p=np.array([v[1] for v in events])
    return np.column_stack(forward.transform(np.degrees(np.arctan2(p[:,1],p[:,0])),np.degrees(np.arctan2(p[:,2],np.hypot(p[:,0],p[:,1])))))

class Coast:
    def __init__(self,xy,forward,inverse):
        low=xy.min(0)-20000;high=xy.max(0)+20000
        margin=box(*low,*high)
        ll=box(*transform(inverse.transform,shapely.segmentize(margin,1000)).bounds)
        with ZipFile(ROOT/"geometry_local/ne_10m_land.zip") as z:
            with shapefile.Reader(**{k:BytesIO(z.read("ne_10m_land."+k)) for k in ("shp","shx","dbf")}) as archive:
                native=mask_from_reader(archive,ll)
        self.land=transform(forward.transform,transform(TO_DEGREES,native))
        shapely.prepare(self.land)
        self.tree=None
        seg=[]
        for part in shapely.get_parts(self.land):
            for ring in shapely.get_rings(part):
                a=shapely.get_coordinates(ring);seg.extend(np.stack([a[:-1],a[1:]],axis=1))
        if seg:self.tree=shapely.STRtree(shapely.linestrings(np.asarray(seg)))

    def __call__(self,xy):
        if self.tree is None:return np.zeros(len(xy),dtype='i1')
        points=shapely.points(xy);(idx,_),dist=self.tree.query_nearest(points,return_distance=True,all_matches=False)
        assert np.array_equal(idx,np.arange(len(xy)))
        result=np.where(shapely.intersects_xy(self.land,*xy.T),2,np.where(dist<=2000,1,0))
        take=np.linspace(0,len(xy)-1,min(len(xy),55),dtype=int)
        exact,_=point_classes(self.land,*xy[take].T)
        assert np.array_equal(exact,result[take])
        return result.astype("i1")

def shuffled(score,band,day,salt):
    # The placebo has the same nearshore count per ascending raw-score decile.
    use=np.flatnonzero(band!=2);idx=use[np.argsort(score[use],kind="stable")]
    rng=np.random.default_rng([20261202,int(day),salt]);mark=np.zeros(len(score),bool)
    for g in np.array_split(idx,10):
        if len(g):mark[g]=rng.permutation(band[g]==1)
    assert mark.sum()==(band==1).sum()
    return mark

def load(day):
    early=day in EARLY
    if early:
        _,entries,aff,inv=adapt.read_truth(day,DATA)
        refs=[(k,p) for k,p,r,c in retained(entries,DATA/"dense_polar_channels"/day) if split(day,r,c)=="cal" and adapt.inside(r,c)]
        old=read(SOURCE/"thresholds.json")["by_day"][day]
        scopes={"calibration":(refs,old["area_km2"])}
        assert Counter(k for k,_ in refs)==old["roles"]
    else:
        sets,aff,inv=reference_sets(day,DATA)
        scopes={k:sets[k] for k in ("full_supported","external_supported")}
    Transformer=scan.geolibs()[1]
    forward=Transformer.from_crs(4326,inv.source_crs,always_xy=True)
    banks={}
    for scope in scopes:
        suffix="_sub" if scope.startswith("external") else ""
        with np.load(DATA/SOURCE.name/(day+suffix+"_calls.npz")) as f:
            banks[scope]=f["ordinary"]
    all_xy=[np.column_stack(aff*(v[:,2]+.5,v[:,1]+.5)) for v in banks.values()]
    all_xy.extend(reference_xy(refs,forward) for refs,_ in scopes.values())
    coast=Coast(np.vstack(all_xy),forward,inv)
    cases={};mapping={}
    for scope,(refs,area) in scopes.items():
        raw=banks[scope]
        assert np.all(raw[1:,0]<=raw[:-1,0])
        xy=np.column_stack(aff*(raw[:,2]+.5,raw[:,1]+.5))
        band=coast(xy);rb=coast(reference_xy(refs,forward))
        if scope.startswith("external"):
            keys=[(int(r),int(c)) for _,r,c in raw]
            absent=np.array([k not in mapping for k in keys],dtype=bool)
            fake=np.zeros(len(raw),bool)
            fake[~absent]=[mapping[k] for k in keys if k in mapping]
            fake[absent]=shuffled(raw[absent,0],band[absent],day,1)
        else:
            fake=shuffled(raw[:,0],band,day,0);mapping={(int(r),int(c)):flag for (_,r,c),flag in zip(raw,fake)}
            assert len(mapping)==len(raw)
        # One scan over a mosaic. No cross-chip suppression is required.
        lon,lat=np.deg2rad(inv.transform(*xy.T))
        xyz=6371008.8*np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
        pos=np.array([v[1] for v in refs]);refrole=np.array([v[0] for v in refs])
        tree=cKDTree(pos)
        near=[sorted(idx,key=lambda j:np.linalg.norm(x-pos[j])) for idx,x in zip(tree.query_ball_point(xyz,200),xyz)]
        cases[scope]=dict(score=raw[:,0].astype(float),near=near,band=band,rb=rb,refrole=refrole,area=area,
                       flags={"uniform":np.zeros(len(raw),bool),"coast":band==1,"random":fake},
                       raw=raw,aff=aff,inv=inv,refs=refs,coast=coast)
        np.savez_compressed(CACHE/(day+"_"+scope+".npz"),coordinates=raw[:,1:],score=raw[:,0],band=band,random=fake)
    return cases

def mark(case,arm,delta):
    score=case["score"]+delta*case["flags"][arm]
    order=np.argsort(-score,kind="stable");roles=case["refrole"];seen=set()
    kinds=np.full(len(order),3,dtype="i1");sites=np.full(len(order),-1,dtype=int)
    for k,i in enumerate(order):
        near=case["near"][i]
        if not near:continue
        s=next((j for j in near if roles[j]=="ship" and j not in seen),None)
        if s is not None:seen.add(s);kinds[k]=0;sites[k]=s
        elif any(roles[j]=="ship" for j in near):kinds[k]=2
        elif any(roles[j]=="uncertain" for j in near):kinds[k]=4
        else:kinds[k]=1
    return score[order],kinds,case["band"][order],sites

def fuse(tables):
    scores=np.concatenate([t[0] for t in tables]);kinds=np.concatenate([t[1] for t in tables])
    ix=np.argsort(-scores,kind="stable")
    return scores[ix],kinds[ix]

def point(scores,kind,n,area,cut):
    if cut is None:return None
    freq=np.bincount(kind[scores>=cut],minlength=5);tp=int(freq[0]);fp=int(freq[1:4].sum())
    return dict(threshold=float(cut),tp=tp,fn=int(n-tp),fp=fp,precision=tp/(tp+fp) if tp+fp else None,
        recall=tp/n if n else None,fp_per_1000_km2=fp*1000/area if area else None,
        breakdown={k:int(v) for k,v in zip(NAMES,freq) if v})

def curve(scores,kind,n,area):
    assert n>0 and area>0 and np.all(scores[:-1]>=scores[1:])
    ends=np.flatnonzero(np.r_[scores[:-1]!=scores[1:],True])
    tp=np.cumsum(kind==0)[ends];fp=np.cumsum((kind>0)&(kind<4))[ends]
    p=tp/np.maximum(tp+fp,1);rec=tp/n
    strict=np.flatnonzero((p>=.9)&(fp*1000/area<=1)&(tp>0));high=np.flatnonzero(rec>=.8)
    ids={"strict":strict[np.argmax(tp[strict])] if len(strict) else None,"recall80":high[0] if len(high) else None}
    return dict(ap=float(np.sum(np.diff(np.r_[0,rec])*p)),max_hits=int(tp[-1]),
            **{k:point(scores,kind,n,area,float(scores[ends[i]])) if i is not None else None for k,i in ids.items()})

def choose(table):
    out={}
    for policy in POLICIES:
        options=[]
        for entry in table:
            delta=entry["delta"];v=entry[policy]
            if v is None:continue
            key=(-v["tp"],v["fp"],abs(delta),delta) if policy=="strict" else (v["fp"],abs(delta),delta)
            options.append((key,delta,v))
        if options:
            _,delta,v=min(options,key=lambda a:a[0])
            out[policy]=dict(delta=delta,threshold=v["threshold"],calibration_point=v)
        else:out[policy]=dict(delta=0.,threshold=None,calibration_point=None)
    return out

def meta(c):
    return dict(area_km2=c["area"],reference={name:dict(Counter(c["refrole"][c["rb"]==i])) for i,name in enumerate(REGIONS)},
        candidate_counts={k:int((c["band"]==i).sum()) for i,k in enumerate(REGIONS)},
        shuffled_near_count=int(c["flags"]["random"].sum()))

def calibrate():
    cases={day:load(day)["calibration"] for day in EARLY};diag={};locks={}
    for arm in ("uniform","coast","random"):
        tables={key:[] for key in (*EARLY,"pooled")}
        for delta in ((0.,) if arm=="uniform" else STEPS):
            rows={d:mark(c,arm,delta) for d,c in cases.items()}
            for subset in ((*EARLY,),*((d,) for d in EARLY)):
                key="pooled" if len(subset)>1 else subset[0]
                n=sum(int((cases[d]["refrole"]=="ship").sum()) for d in subset);area=sum(cases[d]["area"] for d in subset)
                s,k=fuse([rows[d] for d in subset]);tables[key].append({"delta":delta,**curve(s,k,n,area)})
        diag[arm]={k:{"grid":v,"choice":choose(v)} for k,v in tables.items()}
        locks[arm]=diag[arm]["pooled"]["choice"]
    prev=read(SOURCE/"thresholds.json")["locks"]["ordinary"]
    assert all(locks["uniform"][k]["threshold"]==prev["cal_"+k] for k in POLICIES)
    put("calibration.json",dict(meta={d:meta(c) for d,c in cases.items()},results=diag))
    put("locks.json",dict(candidate_offset_grid=STEPS,settings=locks,dates=EARLY))

def region_marks(c,t,cut):
    if cut is None:return None
    out={};sc,k,band,site=t
    for j,name in enumerate(REGIONS):
        take=(band==j)&(sc>=cut)
        hits=(sc>=cut)&(k==0)
        n=int(((c["rb"]==j)&(c["refrole"]=="ship")).sum())
        matched=int((c["rb"][site[hits]]==j).sum())
        out[name]=dict(reference_ships=n,matched_by_reference=matched,missed_by_reference=n-matched,
            count_by_alarm={key:int(np.sum(take&(k==i))) for i,key in enumerate(NAMES)})
    return out

def evaluate():
    locks=read(HERE/"locks.json")["settings"];dates={};stack={};denoms={}
    for day in LATE:
        cases=load(day);dates[day]={}
        for scope,c in cases.items():
            n=int((c["refrole"]=="ship").sum());area=c["area"]
            denoms.setdefault(scope,[]).append((n,area))
            old=read(SOURCE/f"scores_{day}.json")[scope]["models"]["ordinary"]
            report=dates[day][scope]=dict(metadata=meta(c),models={})
            for arm,settings in locks.items():
                report["models"][arm]={}
                for policy,selected in settings.items():
                    delta,cut=selected["delta"],selected["threshold"]
                    t=mark(c,arm,delta);s,k=t[:2];p=point(s,k,n,area,cut);rank=curve(s,k,n,area)
                    if arm=="uniform":
                        assert all(p[key]==old["locked"]["cal_"+policy][key] for key in p)
                        assert abs(rank["ap"]-old["ranking"]["ap_step_noninterpolated"])<1e-12
                    stack.setdefault((scope,arm,policy),[]).append(t)
                    report["models"][arm][policy]=dict(delta=delta,fixed=p,ranking=rank,by_shore=region_marks(c,t,cut))
    pooled={}
    for (scope,arm,policy),rows in stack.items():
        n,area=np.sum(denoms[scope],axis=0);n=int(n)
        score,kind=fuse(rows);delta=locks[arm][policy]["delta"];cut=locks[arm][policy]["threshold"]
        pooled.setdefault(scope,dict(reference_ships=n,area_km2=float(area),models={}))["models"].setdefault(arm,{})[policy]=dict(delta=delta,fixed=point(score,kind,n,area,cut),ranking=curve(score,kind,n,area))
    put("scores.json",dict(dates=dates,pooled=pooled))

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["calibrate","evaluate"]);a=parser.parse_args()
    (calibrate if a.stage=="calibrate" else evaluate)()
