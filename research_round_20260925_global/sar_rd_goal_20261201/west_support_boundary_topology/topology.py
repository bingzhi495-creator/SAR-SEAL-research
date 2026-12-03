"""Test whether missing-observation geometry can rank West RD candidates."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ARMS = ("coverage","true_rays","rotated_rays","reverse_rotation")
WIDTHS = (0.,.125,.25,.5,1.,2.)
CELL = 512
DIRECTIONS = 16
RADII = np.array([4,8,16,32])
angles = 2*np.pi*np.arange(DIRECTIONS)/DIRECTIONS
LAYOUT = np.rint(RADII[:,None,None]*np.column_stack((np.sin(angles),np.cos(angles)))).astype(int)
SPINS = (0,4,8,12)


def cross_ring(omissions, marginal):
    joint = (omissions[...,1:,:]&omissions[...,:-1,:]).mean(-1)
    return (joint-marginal[...,1:]*marginal[...,:-1]).reshape(len(omissions),6)


def rotate(omissions, sign):
    return np.stack([np.roll(omissions[:,:,r],offset*sign,axis=-1)
                     for r,offset in enumerate(SPINS)],axis=2)


def describe(domains):
    if np.any(domains[:,1]&~domains[:,0]):
        raise ValueError("Paired mask is outside the VH support")
    masks = np.stack((~domains[:,0],domains[:,0]&~domains[:,1]),axis=1)
    marginal = masks.mean(-1)
    features = [marginal.reshape(len(masks),8)]
    features.extend(cross_ring(x,marginal) for x in (masks,rotate(masks,1),rotate(masks,-1)))
    return np.column_stack(features),masks.any(axis=(1,2,3))


def sampler(folder, points, audit):
    manifest = audit.read(audit.ordinary(folder/"grid.json"))
    registered = set(manifest["files"])
    blocks = defaultdict(list)
    coarse = (points//CELL)*CELL
    for i, (r,c) in enumerate(coarse):
        blocks[int(r),int(c)].append(i)
    out = np.zeros(len(points),bool)
    inventory = {"loaded_masks":0,"viewed_domain_bytes":0,"unregistered_query_cells":0}
    for (r,c),block in blocks.items():
        name = f"{r}_{c}.npz"
        if name not in registered:
            inventory["unregistered_query_cells"] += len(block)
            continue
        sample = points[block]
        with np.load(audit.ordinary(folder/name),allow_pickle=False) as z:
            view = z["domain"]
            origin = z["offset"]
            ir,ic,nr,nc = z["core"]
        assert view.dtype == np.bool_
        assert tuple(origin+[ir,ic]) == (r,c)
        where = sample-[r,c]
        row,col = where.T
        in_core = (row<nr)&(col<nc)
        assert (where>=0).all()
        inventory["loaded_masks"]+=1
        inventory["viewed_domain_bytes"]+=view.nbytes
        good = np.asarray(block)[in_core]
        out[good] = view[ir+row[in_core],ic+col[in_core]]
    return out,inventory


def measure(data,day,calls,r):
    points = calls[:,1:].astype(int)
    x = points[:,None,None,:] + LAYOUT[None]
    flat,inverse = np.unique(x.reshape(-1,2),axis=0,return_inverse=True)
    parent = "ossdd_dense_detector" if day in r.wind["EARLY"] else "dense_later_replay"
    paths = (data/parent/day,data/"dense_polar_channels"/day)
    fields,inspect = zip(*(sampler(p,flat,r.engine.audit) for p in paths),strict=True)
    mask = np.stack([p[inverse].reshape(len(x),4,16) for p in fields],axis=1)
    features,ready = describe(mask)
    return features,ready,dict(positions=len(points),unique_mask_cells=len(flat),nontrivial=int(ready.sum()),
                               single_vh=int(mask[:,0].sum()),paired=int(mask[:,1].sum()),
                               vh_only_mask_cells=int((fields[0]&~fields[1]).sum()),
                               domain_inventory=dict(zip(("VH","paired"),inspect,strict=True)))


def bank(data,project,day,scopes,r,train=False):
    calls = {s:r.engine.original(data,day,s) for s in scopes}
    active = {s:np.flatnonzero(a[:,0]>=r.CUT) for s,a in calls.items()}
    y = None
    if train:
        file = r.engine.audit.ordinary(data/"rd_local_scale_rank"/f"{day}_features.npz")
        with np.load(file,allow_pickle=False) as input_bank:
            calls["train"] = input_bank["train_calls"]
        ix,roles,_ = r.engine.labelled(data,project,day,calls["train"])
        known = roles>0
        active["train"],y = ix[known],roles[known]==2
    # Exact duplicate coordinates, including overlap of full and isolated late views, are read once.
    source = np.vstack([calls[s][i] for s,i in active.items()])
    _,first,inverse = np.unique(source[:,1:],axis=0,return_index=True,return_inverse=True)
    single,admit,stats = measure(data,day,source[first],r)
    separate = {}
    boundary = 0
    for purpose,ix in active.items():
        entries = inverse[boundary:boundary+len(ix)]
        separate[purpose] = (calls[purpose],ix,single[entries],admit[entries])
        boundary += len(ix)
    assert boundary==len(source)
    return separate,y,stats


def design(raw,feature,arm):
    base = np.column_stack((raw,feature[:,:8]))
    if arm=="coverage":
        return base
    start=8+6*(ARMS.index(arm)-1)
    return np.column_stack((base,feature[:,start:start+6]))


def fit(early):
    raw,features,truth = [],[],[]
    admission = {}
    for day,(records,y,_) in early.items():
        calls,ix,x,valid = records["train"]
        raw.append(calls[ix][valid,0])
        features.append(x[valid])
        truth.append(y[valid])
        admission[day] = {"known_ship":int(y[valid].sum()),"known_nonship":int((~y[valid]).sum()),
                          "geometry_empty_known":int((~valid).sum())}
    raw,feature,y = map(np.concatenate,(raw,features,truth))
    counts = np.bincount(y,minlength=2)
    assert min(counts)>0
    weight = len(y)/(2*counts[y.astype(int)])
    out = {}
    for arm in ARMS:
        x = design(raw,feature,arm)
        mu,sigma = x.mean(0),x.std(0).clip(min=.05)
        model = LogisticRegression(C=.15,solver="lbfgs",tol=1e-9,max_iter=220)
        model.fit((x-mu)/sigma,y,sample_weight=weight)
        out[arm]=(mu,sigma,model)
    return out,{"train_admitted":admission,"known_ship":int(counts[1]),"known_nonship":int(counts[0]),
                "variables":{"coverage":9,"structured":15},"ridge_c":.15}


def frame(data,project,day,scope,measurements,heads,r):
    calls,ix,features,ready=measurements
    e=r.engine
    if day in r.wind["EARLY"]:
        refs,grid=e.references(project,data,day)
        graph,_=e.scene(calls,e.sphere(calls,grid),refs)
    else:
        origin=e.audit.origin(data,day,e.original(data,day,"full"))
        graph=e.scene_for(calls,e.audit.references(project,data,day,origin)[scope],origin)
    p={}
    for arm,(mean,scale,model) in heads.items():
        penalty=np.zeros(len(ix))
        if ready.any():
            v=design(calls[ix][ready,0],features[ready],arm)
            penalty[ready]=model.predict_proba((v-mean)/scale)[:,0]
        p[arm]=penalty
    eligible=~e.two_dates(project,graph.positions[ix])
    return calls[ix],graph,p,eligible


def marked(frames,arm,width,cut,catalogue):
    evaluated={}
    for day,(calls,graph,p,after) in frames.items():
        x=calls.copy()
        x[:,0]-=width*p[arm]
        take=x[:,0]>=cut
        if catalogue:
            take &= after
        evaluated[day]=graph.mark(x[take])
    return evaluated


def snapshots(r,rows,ships,area):
    score=r.engine.earlier_score
    z=r.engine.rank_inputs(rows)
    possible=score.summarize(z,ships,area)
    ans={m:score.snapshot(z,possible[m],ships,area) for m in ("cal_strict","cal_recall80","area","area_precision90")}
    ans["high"]=score.snapshot(z,r.CUT,ships,area)
    return ans


def calibrate(r,frames):
    ships,area=r.engine.EXPECTED_TRAIN_AND_LOCK
    result={}
    for ctx in ("raw","catalogue"):
        catalogue=ctx=="catalogue"
        base=snapshots(r,marked(frames,ARMS[0],0.,r.CUT,catalogue),ships,area)
        wanted={d:c["tp"] for d,c in base["high"]["days"].items()}
        assert wanted=={"20200719":22,"20200724":49}
        table={}
        for arm in ARMS:
            trials=[{"width":w,"points":snapshots(r,marked(frames,arm,w,r.CUT,catalogue),ships,area)} for w in WIDTHS]
            admission=[a for a in trials if all(a["points"]["high"]["days"][d].get("tp",0)>=v
                                                 for d,v in wanted.items())]
            pick=min(admission,key=lambda a:(a["points"]["high"]["fp"],
                a["points"]["high"]["breakdown"].get("explicit_nonship",0),a["width"]))
            table[arm]={"selected":pick,"trials":trials}
        result[ctx]={"reference":base,"minima":wanted,"arms":table}
    return result


def matches(rows):
    return {(day,k) for day,v in rows.items() for _,role,k,_ in v if role=="tp"}


def score(r,early,views,scope,ships,area):
    e=r.engine
    scorer=e.earlier_score
    out={}
    for context,locked in early.items():
        catalogue=context=="catalogue"
        raw=marked(views,ARMS[0],0.,r.CUT,catalogue)
        formerly=matches(raw)
        values={}
        points=locked["reference"]
        high=snapshots(r,raw,ships,area)
        out[context]={"original":high,"arms":values}
        old=r.engine.rank_inputs(raw)
        out[context]["original_july_strict"]=scorer.snapshot(old,points["cal_strict"]["threshold"],ships,area)
        for arm,item in locked["arms"].items():
            selection=item["selected"]
            width=selection["width"]
            labels=marked(views,arm,width,r.CUT,catalogue)
            supported=matches(labels)
            adjusted=e.rank_inputs(labels)
            equal=marked(views,arm,.5,r.CUT,catalogue)
            equal_points=snapshots(r,equal,ships,area)
            strict=selection["points"]["cal_strict"]
            values[arm]={"width":width,"locked_strict":scorer.snapshot(adjusted,strict["threshold"] if strict else None,ships,area),
                         "points_and_high_cut":snapshots(r,labels,ships,area),
                         "same_width_high":equal_points["high"],
                         "same_width_retrospective":{m:equal_points[m] for m in ("cal_recall80","area")},
                         "ship_turnover":{"gained":len(supported-formerly),"lost":len(formerly-supported)}}
    if scope=="full":
        for ctx,pair in (("raw",(136,631)),("catalogue",(135,479))):
            x=out[ctx]["original"]["high"]
            assert (x["tp"],x["fp"])==pair
    return out


def run(data,project,output):
    r=SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    e=r.engine
    early={d:bank(data,project,d,("full",),r,train=True) for d in r.wind["EARLY"]}
    heads,training=fit(early)
    calibration={d:frame(data,project,d,"full",p[0]["full"],heads,r) for d,p in early.items()}
    locked=calibrate(r,calibration)
    lockfile=output/"lock.json"
    e.save(lockfile,{"fitting":training,"by_day":{d:x[2] for d,x in early.items()},"calibration":locked,
                     "late_ref_labels_read_before_lock":False,"formal_confirmation_scored":False})
    digest=sha256(lockfile.read_bytes()).hexdigest()
    print("July locked",digest,{k:{a:x["selected"]["width"] for a,x in v["arms"].items()}
                               for k,v in locked.items()},flush=True)
    later={d:bank(data,project,d,tuple(e.SCOPES),r) for d in r.wind["LATE"]}
    results={}
    for scope,(area,ships) in e.SCOPES.items():
        cases={d:frame(data,project,d,scope,m[0][scope],heads,r) for d,m in later.items()}
        results[scope]=score(r,locked,cases,scope,ships,area)
        print(scope,{k:{a:(v["points_and_high_cut"]["high"]["tp"],v["points_and_high_cut"]["high"]["fp"])
                        for a,v in p["arms"].items()} for k,p in results[scope].items()},flush=True)
    e.save(output/"results.json",{"july_lock_sha256":digest,"masks_only":True,"scopes":results,
        "late_support":{d:p[2] for d,p in later.items()},"formal_confirmation_scored":False})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("project",type=Path)
    cli.add_argument("--out",type=Path,default=HERE)
    args=cli.parse_args()
    sys.path[:0]=[str(args.project/n) for n in ("tools_local","power_rd_projection","")]
    run(args.data,args.project,args.out)
