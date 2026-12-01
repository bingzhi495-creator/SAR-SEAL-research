"""Retrieve the focused view of each independent historical sea patch using July-frozen features."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import MultiPoint
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/"paired_feature_space"))
from paired import fit_map, normalize_rows, ranking
sys.path.insert(0, str(ROOT/"ossdd_dense_detector"))
from dense import normalize, load_models
sys.path.insert(0, str(ROOT/"denmark_sar_teacher/private/geodeps"))
from pyproj import Transformer

DATES = ("20240403", "20241026")
SCOPES = ("geographic","same_part")
SIZES = (16,8,4,2)
ARMS = ("position","shift","brightness")


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def write(file,value):
    file.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf8")


def parts(data,day):
    rows=[]
    if day==DATES[0]:
        for g in range(1,35,3):
            src=ROOT/("marine_observability" if g<7 else "denmark_iw3_repeat")
            folder=src/"private" if g<7 else src/"private"/str(g)
            info=read(src/f"blind_{g}_120.json")
            assert info["group"]==g and info["used_ais"] is False
            rows.extend((g,r["suffix"],folder/("sea_"+r["suffix"]+".npz"),32633) for r in info["parts"])
    else:
        for g in range(1,20,3):
            info=read(ROOT/"october_independent_pass"/f"grid_{g}.json")
            assert info["group"]==g and info["used_broadcast"] is False and info["projection_epsg"]==3035
            folder=data/"october_independent_pass/private"/str(g)
            rows.extend((g,r["suffix"],folder/("sea_"+r["suffix"]+".npz"),3035) for r in info["parts"])
    return rows


def perimeter(xy,r,c):
    # Mean four measured neighbouring centres to obtain each physical cell corner.
    # A full ring of centres exists because the 52-cell context already passed.
    corners=(xy[r-17:r+16,c-17:c+16]+xy[r-16:r+17,c-17:c+16]+
             xy[r-17:r+16,c-16:c+17]+xy[r-16:r+17,c-16:c+17])/4
    return np.concatenate((corners[0],corners[1:,-1],corners[-1,-2::-1],corners[-2:0:-1,0]))


def candidates(data,day):
    values=[]
    records=[]
    for part_id,(g,suffix,path,epsg) in enumerate(parts(data,day)):
        with np.load(path,allow_pickle=False) as f:
            mask,rd,focus=f["mask"],f["power"],f["reference"]
            point=f["xy"]
        assert len(point)==mask.sum() and np.isfinite(point).all()
        if epsg!=3035:
            tf=Transformer.from_crs(epsg,3035,always_xy=True)
            point=np.column_stack(tf.transform(*point.T))
        xy=np.full((*mask.shape,2),np.nan)
        xy[mask]=point
        valid=mask & np.isfinite(rd) & (rd>0) & np.isfinite(focus) & (focus>0)
        fields=[]
        for power in (rd,focus):
            db=np.zeros(power.shape)
            db[valid]=10*np.log10(power[valid])
            field,domain=normalize(db,valid)
            assert np.isfinite(field).all()
            fields.append(field)
        # Requiring all raw observations prevents using the edge of missing coverage.
        group_start=len(values)
        for r in range(17,mask.shape[0],32):
            if r<26 or r+26>mask.shape[0]:
                continue
            for c in range(29,mask.shape[1],32):
                if c<26 or c+26>mask.shape[1] or not valid[r-26:r+26,c-26:c+26].all():
                    continue
                assert domain[r-16:r+16,c-16:c+16].all()
                verts=perimeter(xy,r,c)
                geom=MultiPoint(verts).convex_hull
                assert geom.is_valid and geom.area>0
                key=hashlib.sha256(f"denmark-paired-v1|{day}|{g}|{suffix}|{r}|{c}".encode()).hexdigest()
                block=np.floor(xy[r,c]/61440).astype(int).tolist()
                chips=np.stack([v[r-16:r+16,c-16:c+16] for v in fields])
                steps=[np.linalg.norm(xy[r+1,c]-xy[r,c]),np.linalg.norm(xy[r,c+1]-xy[r,c])]
                values.append((key,geom,verts,block,part_id,chips,steps))
        records.append(dict(part=part_id,source_group=g,joint_cells=int(valid.sum()),complete_lattice_positions=len(values)-group_start))
    return values,records


class Occupied:
    def __init__(self):
        self.cells=defaultdict(list)
        self.geoms=[]

    def add_if_new(self,geom,day):
        x0,y0,x1,y1=np.floor(np.asarray(geom.bounds)/8192).astype(int)
        keys=[(x,y) for x in range(x0,x1+1) for y in range(y0,y1+1)]
        neighbors={i for k in keys for i in self.cells[k]}
        overlap=[self.geoms[i][1] for i in neighbors if self.geoms[i][0].intersection(geom).area>1e-6]
        if overlap:
            return "earlier_day" if any(d!=day for d in overlap) else "same_day"
        index=len(self.geoms)
        self.geoms.append((geom,day))
        for k in keys:
            self.cells[k].append(index)
        return None


def grouped(records,scope):
    table=defaultdict(list)
    for i,row in enumerate(records):
        block,part=row[3:5]
        key=tuple(block) if scope=="geographic" else (*block,part)
        table[key].append(i)
    groups={str(k):[] for k in SIZES}
    extra=0
    for key,arr in sorted(table.items()):
        for size in SIZES:
            n=len(arr)//size*size
            groups[str(size)].extend([dict(indices=arr[j:j+size],block=list(key[:2])) for j in range(0,n,size)])
            arr=arr[n:]
        extra+=len(arr)
    return groups,extra


def features(rows,nets):
    data={}
    for channel,name in enumerate(("rd","focused")):
        chips=np.stack([r[5][channel] for r in rows])
        stats=[]
        for lo,hi in ((12,20),(8,24)):
            q=chips[:,lo:hi,lo:hi].reshape(len(chips),-1)
            stats.extend((q.mean(1),q.std(1),np.quantile(q,.9,axis=1),q.max(1)))
        data[name+"_brightness"]=np.column_stack(stats).astype("f8")
        for arm,models in nets.items():
            entire=[]
            with torch.inference_mode():
                for batch in torch.from_numpy(chips[:,None]).split(64):
                    averages=[]
                    for model in models:
                        z=model.net[:-1](batch)
                        for lo,hi in ((12,20),(8,24)):
                            c=z[:,:,lo:hi,lo:hi]
                            averages.extend([c.mean((2,3)),torch.amax(c,(2,3))])
                    entire.append(torch.cat(averages,1).numpy())
            data[name+"_"+arm]=np.concatenate(entire).astype("f8")
    return data


def prepare(data):
    cache=data/HERE.name/"private"
    cache.mkdir(parents=True,exist_ok=True)
    nets=load_models(data/"ossdd_dense_detector",torch.device("cpu"))
    occupied=Occupied()
    allgroups,info={},{}
    for day in DATES:
        proposed,parts_info=candidates(data,day)
        selected,loss=[],Counter()
        for row in sorted(proposed,key=lambda r:r[0]):
            if len(selected)>=4000:
                loss["cap"]+=1
                continue
            reason=occupied.add_if_new(row[1],day)
            if reason:
                loss[reason]+=1
            else:
                selected.append(row)
        assert selected
        np.savez(cache/(day+".npz"),**features(selected,nets))
        np.savez(cache/("bounds_"+day+".npz"),vertices=np.stack([r[2] for r in selected]))
        allgroups[day]={}
        sizes={}
        for scope in SCOPES:
            allgroups[day][scope],unused=grouped(selected,scope)
            sizes[scope]=dict(groups={k:len(v) for k,v in allgroups[day][scope].items()},unpaired_singletons=unused)
        steps=np.array([r[6] for r in selected])
        nparts=Counter(r[4] for r in selected)
        for ix,q in enumerate(parts_info):
            q["nonoverlap_positions"]=nparts[ix]
        info[day]=dict(polarization="VH" if day==DATES[0] else "VV",parts=parts_info,candidates=len(proposed),
                       kept=len(selected),excluded=dict(loss),neighbor_spacing_m_p05_p50_p95=np.percentile(steps,[5,50,95],axis=0).tolist(),
                       chip_area_km2_p05_p50_p95=np.percentile([r[1].area/1e6 for r in selected],[5,50,95]).tolist(),
                       grouping=sizes)
        print(day,info[day]["kept"],sizes,flush=True)
    write(cache/"groups.json",allgroups)
    write(HERE/"admission.json",info)


def ranked(x,y):
    similarity=normalize_rows(x)@np.swapaxes(normalize_rows(y),1,2)
    target=np.diagonal(similarity,axis1=1,axis2=2)[:,:,None]
    ties=np.isclose(similarity,target,atol=1e-12,rtol=0)
    ranks=1+((similarity>target)&~ties).sum(2)+(ties.sum(2)-1)/2
    return dict(top1=float((ranks<=1).mean()),top3=float((ranks<=3).mean()),mrr=float((1/ranks).mean()),
                mean_rank=float(ranks.mean()),queries=int(ranks.size),groups=len(ranks))


def factors(early,arm):
    z=[]
    pars=[]
    for view in ("rd","focused"):
        x=early[view+"_"+arm]
        mu,sd=x.mean(0),np.maximum(x.std(0),1e-4)
        pars.append((mu,sd))
        z.append((x-mu)/sd)
    a,b=z
    assert len(a)==240 and len(a)==len(b)
    bad=np.roll(b.reshape(-1,16,b.shape[1]),1,axis=1).reshape(b.shape)
    return pars,fit_map(a,b),fit_map(a,bad)


def apply(values,arm,pars):
    return [(values[view+"_"+arm]-mu)/sd for view,(mu,sd) in zip(("rd","focused"),pars)]


def score(data):
    cache=data/HERE.name/"private"
    groups=read(cache/"groups.json")
    published=read(ROOT/"paired_feature_space/results.json")["results"]
    with np.load(data/"paired_feature_space/20200719.npz") as f:
        earlier={k:f[k] for k in f.files}
    with np.load(data/"paired_feature_space/20200724.npz") as f:
        later={k:f[k] for k in f.files}
    params={arm:factors(earlier,arm) for arm in ARMS}
    for arm,(par,mapping,wrong) in params.items():
        x,y=apply(later,arm,par)
        ywrong=np.roll(y.reshape(-1,16,y.shape[1]),1,axis=1).reshape(y.shape)
        for name,a,b in (("direct",x,y),("paired_ridge",x@mapping,y),("wrong_early_ridge",x@wrong,y),("wrong_late_pair",x@mapping,ywrong)):
            assert ranking(a,b)==published[arm][name]
    results={}
    for day in DATES:
        with np.load(cache/(day+".npz")) as f:
            v={k:f[k] for k in f.files}
        results[day]={}
        for scope in SCOPES:
            table={}
            for size in SIZES:
                group=groups[day][scope][str(size)]
                if not group:
                    table[str(size)]=None
                    continue
                ids=np.array([g["indices"] for g in group])
                out=dict(chance=dict(top1=1/size,top3=min(3,size)/size,mrr=sum(1/i for i in range(1,size+1))/size),
                         distinct_blocks=len({tuple(g["block"]) for g in group}),methods={})
                for arm,(par,mapping,wrong) in params.items():
                    x,y=apply(v,arm,par)
                    a,b=x[ids],y[ids]
                    shifted=np.roll(b,1,axis=1)
                    out["methods"][arm]={"direct":ranked(a,b),"paired_ridge":ranked((x@mapping)[ids],b),
                           "wrong_early_ridge":ranked((x@wrong)[ids],b),"wrong_late_pair":ranked((x@mapping)[ids],shifted),
                           "direct_wrong_late_pair":ranked(a,shifted)}
                table[str(size)]=out
            results[day][scope]=table
    write(HERE/"results.json",dict(july_24_reproduction_exact=True,dates=results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","score"))
    p.add_argument("data",type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    prepare(args.data) if args.stage=="prepare" else score(args.data)
