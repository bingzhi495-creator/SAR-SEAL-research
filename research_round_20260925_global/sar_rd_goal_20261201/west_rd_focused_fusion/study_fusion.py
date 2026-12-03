"""Spatial cross-fitting, locked July workpoints, and historical dual-input replay."""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

from fusion import ALPHA, ARMS, RD_CUT, SAR_CUT, candidate_features, corrections, fit_linear, merge

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
sys.path.insert(0,str(PUBLIC/"west_rd_budget_integer"))
from study_budget import (EARLY, EDGE, EXPECTED_TRAIN_AND_LOCK, LATE, MODES, RETRO, SCOPES,
    audit, choose, earlier_score, original, points, references, save, sphere, two_dates)
from early_reference import utm
from replay import Scene

PHYSICAL=("rd","focus","catalogue_rd")
FUSED=("union", *ARMS, "catalogue_union", *("catalogue_"+a for a in ARMS))
FOLD_COUNT=4
BLOCK=10240.
BUFFER=300.


@dataclass
class Frame:
    day: str
    scenes: dict
    rows: dict
    available: dict
    union: object
    folds: np.ndarray
    ids: np.ndarray
    y: np.ndarray


def geometry(xyz):
    x,y,z=xyz.T
    return utm(np.rad2deg(np.arctan2(y,x)),np.rad2deg(np.arctan2(z,np.hypot(x,y))),31)


def spatial(xy):
    cells=np.floor(xy/BLOCK).astype(int)
    lut={}
    folds=[]
    for key in map(tuple,cells):
        if key not in lut:
            lut[key]=int.from_bytes(sha256(f"same-scene-v1/{key[0]}/{key[1]}".encode()).digest()[:4],"big")%FOLD_COUNT
        folds.append(lut[key])
    edge=(xy % BLOCK)
    clear=np.all((edge>=BUFFER)&(edge<=BLOCK-BUFFER),axis=1)
    return np.asarray(folds,dtype=int),clear


def scene(rows,xyz,events):
    ref=np.asarray([p for _,p in events])
    tree=cKDTree(ref)
    nearby=tree.query_ball_point(xyz,200.)
    order={tuple(x):i for i,x in enumerate(rows[:,1:])}
    assert len(order)==len(rows)
    labels=[]
    for p,ids in zip(xyz,nearby,strict=True):
        ordered=sorted(ids,key=lambda i:np.linalg.norm(ref[i]-p))
        ship=[i for i in ordered if events[i][0]=="ship"]
        roles={events[i][0] for i in ids}
        other="ignored" if "uncertain" in roles else ("explicit_nonship" if "nonship" in roles else "unmatched")
        labels.append((ship,other))
    return Scene(xyz,events,labels,order),tree


def labels(pool,xyz,events,tree,folds):
    ref=np.asarray([x for _,x in events])
    ref_fold,clear=spatial(geometry(ref))
    d,i=tree.query(xyz,k=2)
    role=np.array([x[0] for x in events])
    ids=i[:,0]
    has=(d[:,0]<=200.)&(d[:,1]>200.)&clear[ids]&(ref_fold[ids]==folds)
    has &= np.isin(role[ids],("ship","nonship"))
    one={}
    for row in np.flatnonzero(has):
        one.setdefault(ids[row],row)
    r=np.array(list(one.values()),dtype=int)
    y=np.where(role[ids[r]]=="ship",1.,-1.)
    return r,y


def read_frame(data,proj,day,scope,joint_nms=240.):
    suffix="" if scope=="full" else "_sub"
    src=audit.ordinary(data/"paired_dense_teacher"/f"{day}{suffix}_calls.npz")
    with np.load(src,allow_pickle=False) as a:
        rd,focused=a["ordinary"],a["focused_teacher"]
    assert np.isfinite(rd).all() and np.isfinite(focused).all()
    np.testing.assert_array_equal(rd,original(data,day,scope))
    pool=merge(rd,focused,day,joint_nms=joint_nms)
    if day in EARLY:
        events,grid=references(proj,data,day)
        locator=lambda rows:sphere(rows,grid)
    else:
        origin=audit.origin(data,day,original(data,day,"full"))
        events=audit.references(proj,data,day,origin)[scope]
        locator=lambda rows:audit.inverse_utm(audit.points(rows,origin))

    rows=dict(rd=rd,focus=focused,union=pool.rows)
    xyz={k:locator(v) for k,v in rows.items()}
    geometry_by_source={k:scene(rows[k],v,events) for k,v in xyz.items()}
    places={k:p[0] for k,p in geometry_by_source.items()}
    chart={k:two_dates(proj,v) for k,v in xyz.items()}
    folds,_=spatial(geometry(xyz["union"]))
    if day in EARLY:
        idx,y=labels(pool,xyz["union"],events,geometry_by_source["union"][1],folds)
    else:
        idx,y=np.empty(0,int),np.empty(0)
    return Frame(day,places,rows,chart,pool,folds,idx,y)


def estimate(frames, include_oof):
    model={}
    recorded={}
    by_day={}
    fitting_y=np.concatenate([f.y for f in frames])
    fitting_fold=np.concatenate([f.folds[f.ids] for f in frames])
    for f in frames:
        by_day[f.day]=dict(unique_label_ships=int((f.y==1).sum()),
                           unique_label_nonship=int((f.y==-1).sum()), labelled_by_fold=np.bincount(f.folds[f.ids],minlength=FOLD_COUNT).tolist())
    oof={f.day:{} for f in frames}
    for arm in ARMS:
        rows={f.day:candidate_features(f.union,arm) for f in frames}
        fit_x=np.vstack([rows[f.day][f.ids] for f in frames])
        w,full=fit_linear(fit_x,fitting_y)
        model[arm]=w
        folds=[]
        if include_oof:
            values={f.day:np.full(len(f.union.rows),np.nan) for f in frames}
            for k in range(FOLD_COUNT):
                train=fitting_fold!=k
                wk,info=fit_linear(fit_x[train],fitting_y[train])
                folds.append(dict(fold=k,heldout_known=int((~train).sum()),**info))
                for f in frames:
                    use=f.folds==k
                    values[f.day][use]=corrections(rows[f.day][use],wk)
            for f in frames:
                assert np.isfinite(values[f.day]).all()
                oof[f.day][arm]=values[f.day]
        recorded[arm]=dict(all_early=full,coefficients_sha256=sha256(w.astype("<f8").tobytes()).hexdigest())
        if include_oof:
            recorded[arm]["training_folds"]=folds
    return model,dict(by_day=by_day,heads=recorded,capacity=7),oof


def select(name):
    source=name.removeprefix("catalogue_")
    return (source if source in ("rd","focus") else "union",
            source if source in ARMS else None,name.startswith("catalogue_"))


def widths(name):
    return ALPHA if select(name)[1] is not None else (0.,)


def inputs(frame,name,w,scores):
    modality,arm,use_chart=select(name)
    rows=frame.rows[modality]
    keep=~frame.available[modality] if use_chart else np.ones(len(rows),bool)
    if arm and w:
        rows=np.column_stack((rows[:,0]+w*scores[arm],rows[:,1:]))
    return modality,rows[keep]


def marked(frame,name,w,scores):
    m,rows=inputs(frame,name,w,scores)
    return frame.scenes[m].mark(rows)


def as_ranked(observations):
    return {d:[v[:2] for v in marks] for d,marks in observations.items()}


def fixed_base():
    earlier=audit.read(EDGE/"lock.json")["locked"]
    external=audit.read(PUBLIC/"paired_dense_teacher"/"thresholds.json")["locks"]
    return {"rd":{k:earlier["original"][k]["point"]["threshold"] for k in MODES},
            "catalogue_rd":{k:earlier["catalogue"][k]["point"]["threshold"] for k in MODES},
            "focus":{k:external["focused_teacher"][k] for k in MODES}}


def frame_info(f):
    u=f.union
    return dict(ships=len(f.scenes["rd"].ship_ids),rd=len(f.rows["rd"]),focus=len(f.rows["focus"]),
       reciprocal_pairs_before=u.pairs_before_suppression,union_before=u.union_before_suppression,
       union_after=len(u.rows),union_paired=int(u.paired.sum()),union_focus_origins=int(u.from_focus.sum()),
       union_focus_only=int((u.from_focus&~u.paired).sum()))


def calibrate(data,proj,output,joint_nms=240.):
    frames=[read_frame(data,proj,day,"full",joint_nms) for day in EARLY]
    _,training,oof=estimate(frames,True)
    n,area=EXPECTED_TRAIN_AND_LOCK
    assert sum(len(f.scenes["rd"].ship_ids) for f in frames)==n
    report={}
    for arm in FUSED:
        report[arm]=[]
        for w in widths(arm):
            m=as_ranked({f.day:marked(f,arm,w,oof[f.day]) for f in frames})
            report[arm].append(dict(strength=w,**points(m,n,area,MODES)))
    lock={a:{k:choose(o,k) for k in MODES} for a,o in report.items()}
    base={}
    for name,b in fixed_base().items():
        ranked=as_ranked({f.day:marked(f,name,0.,{}) for f in frames})
        base[name]={k:dict(strength=0.,point=earlier_score.snapshot(ranked,t,n,area)) for k,t in b.items()}
    for name,k in (("rd","original"),("catalogue_rd","catalogue")):
        assert base[name]==audit.read(EDGE/"lock.json")["locked"][k]
    geometry_rule={} if joint_nms==240. else {"joint_nms_m":joint_nms,"sensitivity_after_primary_development":True}
    save(output,dict(**geometry_rule,cal_spatial_blocks=True,n_ships=n,area_km2=area,early_population={f.day:frame_info(f) for f in frames},
        training=training,base=base,locked=lock,trials=report,late_references_used=False,formal_confirmation_scored=False))


def unique_at(frame,arm,w,scores,t):
    if t is None:
        return 0
    m,calls=inputs(frame,arm,w,scores)
    called=calls[calls[:,0]>=t]
    graph=frame.scenes[m]
    if not len(called):
        return 0
    idx=np.array([graph.order[tuple(rc)] for rc in called[:,1:]])
    ref=np.asarray([p for _,p in graph.events])
    d,j=cKDTree(ref).query(graph.positions[idx],k=2)
    flags=np.array([r=="ship" for r,_ in graph.events])
    use=(d[:,0]<=120.)&(d[:,1]>200.)&flags[j[:,0]]
    return len(np.unique(j[use,0]))


def replay(data,proj,source,output):
    lock=audit.read(source)
    assert not lock["late_references_used"] and not lock["formal_confirmation_scored"]
    joint_nms=lock.get("joint_nms_m",240.)
    w,training,_=estimate([read_frame(data,proj,d,"full",joint_nms) for d in EARLY],False)
    for arm in ARMS:
        assert training["heads"][arm]["coefficients_sha256"]==lock["training"]["heads"][arm]["coefficients_sha256"]
    old=audit.read(EDGE/"results.json")["scopes"]
    result={}
    for scope,(area,n) in SCOPES.items():
        frames=[read_frame(data,proj,d,scope,joint_nms) for d in LATE]
        assert sum(len(f.scenes["rd"].ship_ids) for f in frames)==n
        current={f.day:{a:corrections(candidate_features(f.union,a),w[a]) for a in ARMS} for f in frames}
        summary={}
        for a in (*PHYSICAL,*FUSED):
            selected=(lock["base"]|lock["locked"])[a]
            fixed={}
            uniq={}
            for mode,item in selected.items():
                width=item["strength"]
                actual=None if item["point"] is None else item["point"]["threshold"]
                marks=as_ranked({f.day:marked(f,a,width,current[f.day]) for f in frames})
                fixed[mode]=earlier_score.snapshot(marks,actual,n,area)
                uniq[mode]=sum(unique_at(f,a,width,current[f.day],actual) for f in frames)
                if mode=="cal_recall80":
                    retro=points(marks,n,area,RETRO)
            fixed_1=as_ranked({f.day:marked(f,a,1.,current[f.day]) for f in frames})
            summary[a]=dict(locked=fixed,unique120=uniq,retrospective=retro,with_fixed_width1=points(fixed_1,n,area,RETRO))
        for name,k in (("rd","original"),("catalogue_rd","catalogue")):
            assert all(summary[name][x]==old[scope]["methods"][k][x] for x in ("locked","retrospective"))
        result[scope]=dict(known_ships=n,area_km2=area,days={f.day:frame_info(f) for f in frames},methods=summary)
    save(output,dict(lock_sha256=sha256(source.read_bytes()).hexdigest(), scopes=result,
                    consumes_contemporaneous_focus_at_test_time=True,formal_confirmation_scored=False))


def verify(data,project,work=HERE,joint_nms=240.):
    with TemporaryDirectory(prefix="west_fusion_repeat_") as t:
        lock=Path(t)/"lock.json"
        result=Path(t)/"results.json"
        calibrate(data,project,lock,joint_nms)
        replay(data,project,lock,result)
        for p in (lock,result):
            assert p.read_bytes()==(work/p.name).read_bytes()
        save(work/"verification.json",dict(byte_exact=True,rd_baseline_exact=True,
            lock_sha256=sha256(lock.read_bytes()).hexdigest(),results_sha256=sha256(result.read_bytes()).hexdigest(),
            formal_confirmation_scored=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("calibrate","replay","verify"))
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("--output-dir",type=Path,default=HERE)
    p.add_argument("--joint-nms",type=float,choices=(120.,240.),default=240.)
    a=p.parse_args()
    if a.phase=="calibrate":
        calibrate(a.data,a.project,a.output_dir/"lock.json",a.joint_nms)
    elif a.phase=="replay":
        replay(a.data,a.project,a.output_dir/"lock.json",a.output_dir/"results.json")
    else:
        verify(a.data,a.project,a.output_dir,a.joint_nms)