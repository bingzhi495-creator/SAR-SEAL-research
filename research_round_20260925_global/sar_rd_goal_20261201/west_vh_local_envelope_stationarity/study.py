"""Measure near-range-corrected native slow-time amplitude stability on archived RD alarms."""
import argparse
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
NAMES = ("center_variation", "true_contrast_variation", "shifted_side_variation", "median_power_contrast")
EARLY = ("20200719","20200724")
LATE = ("20200824","20200910")
EXPECTED = dict(zip((EARLY[1],*LATE), (108,174,469), strict=True))
SIDE = np.r_[0:5,12:17]


def module(relative):
    return SimpleNamespace(**runpy.run_path(str(PUBLIC/relative)))


def measure(crops):
    power = np.square(np.abs(crops.astype(np.complex128)))
    blocks = power.reshape(-1,8,8,17).mean(axis=2)
    floor = power.mean(axis=(1,2))*1e-12
    center = 10*np.log10(np.maximum(blocks[:,:,7:10].mean(axis=2),floor[:,None]))
    local_side = 10*np.log10(np.maximum(np.median(blocks[:,:,SIDE],axis=2),floor[:,None]))
    c,s = np.diff(center),np.diff(local_side)
    alternatives = np.stack((c, c-s, c-np.roll(s,3,axis=1)),axis=2)
    motion = np.quantile(abs(alternatives),.75,axis=1)
    return np.column_stack((motion,np.median(center-local_side,axis=1)))


def retain(reader, ext, project, view, chart, swath, raw, api):
    header=ext.source_header(project,chart,view.product,swath)
    safely=project/"engineering_local"/"safe_annotations"
    ext.ordinary(safely/view.product/f"IW{swath}.xml")
    parameters=api[8](header,safely,len(raw))
    geo=parameters[0]
    corners=np.column_stack(view.mapper(geo.longitudes,geo.latitudes))
    middle=corners.mean(axis=0)
    radius=np.linalg.norm(corners-middle,axis=1).max()+100
    ids=np.asarray(view.tree.query_ball_point(middle,radius),dtype=int)
    row,col=api[6](geo,view.lat[ids],view.lon[ids])
    inside=(row>=0)&(row<=511)&(col>=0)&(col<=511)
    ids,row,col=ids[inside],row[inside],col[inside]
    if not len(ids):
        return
    center=np.rint(geo.pulse(row)+.5).astype(int)
    slant=np.rint(api[7](parameters,center-.5,row,col)[0]).astype(int)
    physical=geo.valid(center,slant)
    ids,row,center,slant=ids[physical],row[physical],center[physical],slant[physical]
    tt,xx,_,_,support=reader.window_parts(geo,center,slant,64,17)
    margin=np.minimum.reduce((row,511-row,center-32,len(raw)-center-32,slant-8,511-8-slant))
    better=(margin>view.room[ids]) | ((margin==view.room[ids])&(chart<view.owner[ids]))
    choose=np.flatnonzero(support&better)
    for start in range(0,len(choose),32):
        candidate=choose[start:start+32]
        crops=raw[tt[candidate,:,None],xx[candidate,None,:]]
        nonzero=np.isfinite(crops).all(axis=(1,2))&np.any(crops[:,1:-1]!=0,axis=(1,2))
        available=candidate[nonzero]
        valid=ids[available]
        view.values[valid]=measure(crops[nonzero])
        view.room[valid]=margin[available]
        view.owner[valid]=chart
        view.swath[valid]=int(swath)
        view.observed[valid]=True


def fit_early(archive,frames):
    base=archive.markings(frames)
    seen={day:archive.seen(rows) for day,rows in base.items()}
    roles={day:archive.counts(rows) for day,rows in base.items()}
    original_extra=sum(x["extras"] for x in roles.values())
    original_ship=sum(x["ships"] for x in roles.values())
    if (original_ship,original_extra)!=(71,316):
        raise ValueError("The original frozen July working point did not reproduce")
    gates={}
    for i,key in enumerate(NAMES):
        values=frames[EARLY[1]][2][:,i]
        unique=np.unique(values[np.isfinite(values)])
        trials=[None,*unique.tolist(),float(np.nextafter(unique[-1],np.inf))] if len(unique) else [None]
        eligible=[]
        for cut in trials:
            candidate=archive.markings(frames,i,cut)
            if not all(seen[day]<=archive.seen(rows) for day,rows in candidate.items()):
                continue
            remaining=sum(row[1]=="explicit_nonship" for rows in candidate.values() for row in rows)
            discarded=sum(len(base[day])-len(rows) for day,rows in candidate.items())
            eligible.append((remaining,discarded,cut is not None,cut))
        winner=min(eligible)
        performance={d:archive.counts(rows) for d,rows in archive.markings(frames,i,winner[-1]).items()}
        gates[key]={"threshold":winner[-1],"confirmed_nonship":winner[0],"all_alerts_removed":winner[1],
                    "number_ship_safe":len(eligible),"threshold_options":len(trials),"early_roles":performance}
    return roles,gates


def near_score_pairs(status, raw, feature, swath, ready):
    a,b=(np.flatnonzero(ready&(status==role)) for role in ("tp","explicit_nonship"))
    logit=abs(raw[a,None]-raw[b])
    contrast=abs(feature[a,None,3]-feature[b,3])
    eligible=(logit<=.15)&(contrast<=2)&(swath[a,None]==swath[b])
    cost=np.where(eligible,logit/.15+contrast/2,1000.)
    i,j=linear_sum_assignment(cost)
    matched=eligible[i,j]
    A,B=a[i[matched]],b[j[matched]]
    differences=feature[B]-feature[A]
    correction=differences[:,1]-differences[:,2]
    return {"matches":len(A),"match_count_by_IW":dict(Counter(str(x) for x in swath[A])),
            "nonship_minus_ship_median":dict(zip(NAMES,np.median(differences,axis=0).tolist())) if len(A) else None,
            "nonship_minus_ship_true_minus_shifted_median":float(np.median(correction)) if len(A) else None,
            "ship_true_greater":int((differences[:,1]<0).sum()),
            "nonship_true_greater":int((differences[:,1]>0).sum())}


def diagnostics(day, graph, high, scores, swath):
    replay=graph.mark(high)
    roles=np.array([row[1] for row in replay])
    if not np.array_equal([x[0] for x in replay],high[:,0]):
        raise ValueError(f"Threshold-free native read went out of the archive order: {day}")
    present=np.isfinite(scores).all(axis=1)
    known=present&np.isin(roles,("tp","explicit_nonship"))
    metrics={}
    for name,subset in (("ship",known&(roles=="tp")),("confirmed_nonship",known&(roles=="explicit_nonship"))):
        d=scores[subset]
        metrics[name]={"n":len(d),"median_raw_readouts":dict(zip(NAMES,np.median(d,axis=0).tolist())) if len(d) else None,
                       "true_minus_shifted_dB_quantiles":np.quantile(d[:,1]-d[:,2],[.1,.5,.9]).tolist() if len(d) else None}
    return {"ordinary_present_original_roles":dict(Counter(roles[present])),
            "ordinary_fallback_original_roles":dict(Counter(roles[~present])),
            "known_role_readout_summary":metrics,
            "same_support_auc":{name:float(roc_auc_score(roles[known]=="tp",scores[known,i]))
                                for i,name in enumerate(NAMES)},
            "matched_date_swath_score_static_contrast":near_score_pairs(roles,high[:,0],scores,swath,present)}


def run(project,data,out):
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project)
    sys.path[:0]=[str(PUBLIC/"west_short_cnn_scene"),*(str(project/p) for p in (
        "tools_local","power_rd_projection","local_rd_input",""))]
    archive=module("west_native_slant_crosslook_gate/study.py")
    ext=module("west_native_window_transfer/extract.py")
    previous=sys.path[:]
    before=set(sys.modules)
    api=ext.bind(project)
    for name in set(sys.modules)-before:
        location=getattr(sys.modules[name],"__file__",None)
        if location and any(Path(location).is_relative_to(root) for root in (PUBLIC,project)):
            del sys.modules[name]
    sys.path[:]=previous
    import vh_reader as reader

    cfar=module("west_joshi_rd_cfar_baseline/cfar.py")
    r=module("rd_native_spectral_filter/rd_filter.py")
    original=r.engine.audit.read(PUBLIC/"paired_dense_teacher/thresholds.json")["locks"]["ordinary"]
    assert original["cal_recall80"]==r.CUT
    pairs={}
    for day in (*EARLY,*LATE):
        whole=r.engine.original(data,day,"full")
        pairs[day]=whole,whole[whole[:,0]>=r.CUT]
    view={day:archive.clusters(ext,reader,r,project,data,day,pairs[day][1],api) for day in EXPECTED}
    for day, v in view.items():
        v.swath=np.zeros(len(pairs[day][1]),int)
    archive.stream.__globals__["retain"]=retain
    physical_early=archive.stream(reader,ext,project,view,api,(EARLY[1],))
    if int(view[EARLY[1]].observed.sum()) != EXPECTED[EARLY[1]]:
        raise ValueError("Exact July 64x17 archived support coverage did not reproduce")
    early=archive.reassociate(r,cfar,data,project,pairs,view,EARLY)
    original_july,gates=fit_early(archive,early)
    archive.write(out/"lock.json",{"protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        "july_original":original_july,"gates":gates,"ordinary_early_archive":physical_early,
        "july19_waveforms_read_for_this_method":False,"late_waveforms_or_reference_read_before_calibration_lock":False})
    print("July frozen:",gates,flush=True)
    late_archive=archive.stream(reader,ext,project,view,api,LATE)
    late=archive.reassociate(r,cfar,data,project,pairs,view,LATE)
    baseline=archive.late_points(archive.markings(late),original["cal_strict"])
    if (baseline["high"]["ships"],baseline["high"]["extras"])!=(136,631):
        raise ValueError("The historical late original point changed")
    coverage={d:{"high_original":len(pairs[d][1]),"previous_64x17":EXPECTED[d],
                 "new_ordinary_support":int(v.observed.sum()),
                 "complete_feature_support":int(np.isfinite(v.values).all(axis=1).sum())} for d,v in view.items()}
    if any(q["previous_64x17"]!=q["new_ordinary_support"] or q["complete_feature_support"]!=q["new_ordinary_support"]
           for q in coverage.values()):
        raise ValueError(f"Archived coverage or new common-feature support differs: {coverage}")
    points={key:archive.late_points(archive.markings(late,i,gates[key]["threshold"]),original["cal_strict"])
            for i,key in enumerate(NAMES)}
    diag={day:diagnostics(day,*late[day],view[day].swath) for day in LATE}
    archive.write(out/"results.json",{"original":baseline,"locked":points,"coverage":coverage,
        "late_diagnostic":diag,"source":late_archive,"new_training_or_formal_scoring":False})
    print("Coverage",coverage,"late high",{k:v["high"] for k,v in points.items()},flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    if args.verify:
        with TemporaryDirectory(prefix="verify_local_envelope_",dir=HERE) as temp:
            path=Path(temp)
            run(args.project,args.data,path)
            names=("lock.json","results.json")
            if any((path/n).read_bytes()!=(HERE/n).read_bytes() for n in names):
                raise ValueError("Independent replay disagrees")
        module("west_native_slant_crosslook_gate/study.py").write(HERE/"verification.json",{
            "byte_identical_independent_replay":True,
            "sha256":{n:sha256((HERE/n).read_bytes()).hexdigest() for n in (*names,"study.py")}})
    else:
        run(args.project,args.data,HERE)


if __name__=="__main__":
    main()
