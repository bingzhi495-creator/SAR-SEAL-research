"""Extract anonymous within-pass response statistics from retained historic RD proposal banks."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit

HERE=Path(__file__).resolve().parent
EARLY=("20200719","20200724"); LATE=("20200824","20200910")
RADII=(12,30,60)


def get(p):return json.loads(p.read_bytes())
def out(name,x):(HERE/name).write_text(json.dumps(x,indent=2,allow_nan=False)+"\n",encoding="utf8")


def bank(data,day,scope):
    if day in EARLY and scope=="train":
        file=data/"peak_aligned_identity"/f"{day}_blind.npz";key="calls"
    elif (day in EARLY and scope=="cal") or (day in LATE and scope=="full"):
        file=data/"dual_source_control"/f"{day}_calls.npz";key="position"
    elif day in LATE and scope=="sub":
        file=data/"paired_rd_external_water"/f"{day}_calls.npz";key="position"
    else:raise ValueError("Unregistered day or domain")
    with np.load(file,allow_pickle=False) as z:return z[key]


def masks(data,day,scope):
    folder=data/"dense_polar_channels"/day
    if scope=="sub":
        with np.load(data/"multidate_dense_control"/f"{day}_domain.npz") as z:
            return {tuple(map(int,k.split("_"))):z[k] for k in z.files}
    result={}
    for file in get(folder/"grid.json")["files"]:
        with np.load(folder/file) as z:
            r0,c0=z["offset"];sr,sc,h,w=z["core"]
            top,left=int(r0+sr),int(c0+sc)
            a=z["domain"][sr:sr+h,sc:sc+w]
        assert top%512==left%512==0
        if scope in ("train","cal"):
            name=f"{day}/{top//512}/{left//512}".encode()
            cal=int.from_bytes(hashlib.sha256(name).digest()[:4],"big")%3==0
            if cal!=(scope=="cal"):continue
            rr,cc=np.ogrid[:h,:w]
            a&=(rr>=32)&(rr<480)&(cc>=32)&(cc<480)
        result[(top,left)]=a
    return result


def disk(r):
    y=np.arange(-r,r+1)
    width=np.sqrt(r*r-y*y).astype(int)
    return y,width,int(np.sum(2*width+1))


def ring_cells(points,domains):
    grouped=defaultdict(list)
    for i,(r,c) in enumerate(points):grouped[(r//512*512,c//512*512)].append(i)
    counts=np.zeros((len(points),2),int)
    qa=0
    for (top,left),ids in grouped.items():
        patch=np.zeros((632,632),bool)
        for br in (top-512,top,top+512):
            for bc in (left-512,left,left+512):
                if (br,bc) not in domains:continue
                source=domains[br,bc]
                r,c=max(top-60,br),max(left-60,bc)
                rh,ch=min(top+572,br+source.shape[0]),min(left+572,bc+source.shape[1])
                if rh<=r or ch<=c:continue
                patch[r-top+60:rh-top+60,c-left+60:ch-left+60]=source[r-br:rh-br,c-bc:ch-bc]
        rows,cols=(points[ids]-[top-60,left-60]).T
        assert patch[rows,cols].all()
        prefix=np.pad(np.cumsum(patch,axis=1,dtype=np.int32),((0,0),(1,0)))
        totals=[]
        for r in RADII:
            dy,dx,_=disk(r)
            lines=rows[:,None]+dy
            totals.append((prefix[lines,cols[:,None]+dx+1]-prefix[lines,cols[:,None]-dx]).sum(1))
        counts[ids]=np.diff(totals,axis=0).T
        # Recompute one window per active block by explicit two-dimensional masks.
        y,x=np.mgrid[-60:61,-60:61]
        sq=x*x+y*y
        center=patch[rows[0]-60:rows[0]+61,cols[0]-60:cols[0]+61]
        assert all(np.count_nonzero(center&(sq>lo*lo)&(sq<=hi*hi))==counts[ids[0],k]
                   for k,(lo,hi) in enumerate(zip(RADII,RADII[1:])))
        qa+=1
    return counts,qa


def permutation(features,ok,day,scope,seed):
    # A true permutation of eligible candidates inside predeclared, outcome-free strata.
    rng=np.random.default_rng(np.random.SeedSequence([int(day),sum(scope.encode()),seed]))
    idx=np.flatnonzero(ok)
    border=np.quantile(features[idx,0],[1/3,2/3])
    groups=defaultdict(list)
    for i in idx:
        group=(np.searchsorted(border,features[i,0]), *np.searchsorted([.5,.8],features[i,1:3],side="right"))
        groups[group].append(i)
    perm=np.arange(len(ok))
    for rows in groups.values():
        order=rng.permutation(rows)
        perm[order]=np.roll(order,1)
    assert np.array_equal(np.sort(perm),np.arange(len(ok)))
    return perm,int(np.sum(ok&(perm==np.arange(len(ok)))))


def extract(data,day,scope,cut):
    calls=bank(data,day,scope)
    points=calls[:,1:].astype(int)
    assert np.array_equal(points,calls[:,1:])
    ds=masks(data,day,scope)
    cells,qa=ring_cells(points,ds)
    ideal=np.diff([disk(r)[-1] for r in RADII])
    coverage=cells/ideal
    ok=(coverage>=.2).all(1)
    result=np.zeros((len(calls),11))
    result[:,0]=calls[:,0];result[:,1:3]=coverage
    tree=cKDTree(points)
    all_neighbors=tree.query_ball_point(points,60.)
    for i,ids in enumerate(all_neighbors):
        ids=np.array(ids,dtype=int)
        d=np.sum(np.square(points[ids]-points[i]),axis=1)
        for j,(lo,hi) in enumerate(zip(RADII,RADII[1:])):
            sel=ids[(d>lo*lo)&(d<=hi*hi)]
            if not len(sel):continue
            assert cells[i,j]>0
            probs=expit(calls[sel,0])
            area=cells[i,j]*.0004
            result[i,3+j*4:7+j*4]=[len(sel)/area,np.count_nonzero(calls[sel,0]>=cut)/area,probs.mean(),probs.max()]
    vals={"x":result,"ok":ok}
    fixed={}
    for seed in (271,619):
        perm,n=permutation(result,ok,day,scope,seed)
        vals[f"perm{seed}"]=perm;fixed[str(seed)]=n
    cache=data/HERE.name;cache.mkdir(exist_ok=True,parents=True)
    np.savez(cache/f"{day}_{scope}_input.npz",**vals)
    return {"candidates":len(calls),"admitted":int(ok.sum()),"fallback":int((~ok).sum()),
            "fixed_20m_cells":int(sum(v.sum() for v in ds.values())),"ideal_ring_cells":ideal.tolist(),
            "median_effective_fraction":np.median(coverage,axis=0).tolist(),"eligible_singletons_in_null":fixed,
            "direct_ring_checks":qa,"bright_score_threshold":cut}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);a=p.parse_args()
    cut=float(np.quantile(np.concatenate([bank(a.data,d,"train")[:,0] for d in EARLY]),.90))
    result={}
    for day in (*EARLY,*LATE):
        result[day]={}
        for scope in (("train","cal") if day in EARLY else ("full","sub")):
            result[day][scope]=extract(a.data,day,scope,cut)
            print(day,scope,result[day][scope]["admitted"],flush=True)
    out("admission.json",result)
