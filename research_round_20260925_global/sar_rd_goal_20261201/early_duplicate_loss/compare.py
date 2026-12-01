"""Compare retained duplicate supervision, targeted ignore, and a same-flight random ignore control."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from sklearn.base import clone

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
for folder in ("early_dual_transfer","early_supervision_audit"):
    sys.path.insert(0,str(ROOT/folder))
from compare_boxes import pixel_metrics
from experiment import features,fit,load,replace_scores,save,score,select,spatial,summarize,training_targets


def masks(records,boxes,keys,owner):
    role_map=training_targets(records,boxes)
    records_by={r["id"]:r for r in records}
    role=np.concatenate([role_map[k] for k in keys])
    flights=np.array([records_by[k]["scene"] for k in owner])
    chosen=[]
    for k in keys:
        gt=[r["box"] for r in records_by[k]["objects"] if r["role"]=="ship"]
        original=role_map[k]
        if gt:
            iou,_=pixel_metrics(np.asarray(boxes[k]["boxes"]).reshape(-1,4),np.array(gt))
            chosen.extend((np.array(original)=="duplicate")&(iou.max(axis=1)>=.3))
        else:
            chosen.extend([False]*len(original))
    targeted=np.array(chosen,dtype=bool)
    rng=np.random.Generator(np.random.PCG64(43))
    random=np.zeros_like(targeted)
    by_scene={}
    for s in sorted(set(flights)):
        candidates=np.flatnonzero((flights==s)&(role=="duplicate"))
        n=int(np.sum(targeted&(flights==s)))
        random[rng.choice(candidates,size=n,replace=False)]=True
        by_scene[s]=dict(duplicates=len(candidates),targeted=n,random=int(np.sum(random&(flights==s))),
                         intersection=int(np.sum(random&targeted&(flights==s))))
    audit=load(ROOT/"early_supervision_audit/summary.json")["by_geographic_role"]["duplicate"]
    assert role.size==1132 and int(np.sum(role=="duplicate"))==audit["candidates"]==175
    assert int(targeted.sum())==int(random.sum())==audit["ship"]["overlap_0.3"]["candidates"]==34
    return role,{"full":np.zeros_like(targeted),"targeted":targeted,"random":random},by_scene


def run():
    source=ROOT/"early_dual_inputs/private"
    proposal=load(source/"train_boxes.json")
    rec=load(source/"train_records.json")
    images=ROOT/"power_rd_dual/private"
    data,_,owner,keys=features(proposal,images/"images_vv_train",images/"images_vh_train")
    x,ok=data["dual"]
    role,omit,details=masks(rec,proposal,keys,owner)
    scaler,full=fit(x,role,ok)
    retained=ok&(role!="ignore")
    tags=np.where(role=="ship","ship",np.where(role=="nonship","nonship","other"))
    sw=np.zeros(len(role))
    for tag,share in (("ship",.5),("nonship",.25),("other",.25)):
        mask=retained&(tags==tag)
        sw[mask]=share*retained.sum()/mask.sum()
    heads={"full":(scaler,full)}
    for name in ("targeted","random"):
        use=retained&~omit[name]
        adjusted=clone(full).fit(scaler.transform(x[use]),role[use]=="ship",sample_weight=sw[use])
        heads[name]=(scaler,adjusted)
    assert np.isclose(sw[omit["targeted"]].sum(),sw[omit["random"]].sum())
    train_info={name:dict(Counter(role[ok&~exclude])) for name,exclude in omit.items()}
    boxes=load(ROOT/"early_disjoint/private/early.json")
    val,raw,_,ids=features(boxes,images/"images_vv_val",ROOT/"power_rd_projection/private/ridge")
    xv,valid=val["dual"]
    assert len(ids)==311 and len(raw)==15845
    base_path=ROOT/"early_dual_transfer/private/calibration/dual.json"
    baseline=load(base_path)
    old=np.concatenate([baseline[k]["scores"] for k in ids])
    paths={}
    max_error=None
    for name,head in heads.items():
        z=score(xv,*head,raw,valid)
        if name=="full":
            max_error=float(np.max(np.abs(old-z)))
            assert max_error<1e-9
            paths[name]=base_path
        else:
            paths[name]=OUT/"private"/(name+".json")
            save(paths[name],replace_scores(ids,boxes,z))
    report=dict(train_by_product=details,training_effective_roles=train_info,refit_full_max_abs_score_error=max_error,
        original_weight_removed={name:float(sw[removed].sum()) for name,removed in omit.items()},
        normalization="fixed full scaler; retained sample weights identical",
        original_verification="historical full scores retained at exact equality thresholds",n_charts=len(ids),
        candidates=len(raw),coasts={})
    thresholds=None
    original=load(ROOT/"early_dual_transfer/locked_thresholds.json")["dual"]
    base={name:original for name in heads}
    p=ROOT/"engineering_local"
    for coast,mask in (("ne","val_searchable_water.geojson"),("gshhg","val_water_gshhg_full.geojson")):
        area,roles,calls=spatial(paths,p/mask,p/"val_searchable.geojson",p/"SLCvalidation.csv",ROOT/"weak_ranking/val_private")
        if thresholds is None:
            thresholds=select(area,roles,calls)
            assert thresholds["full"]==original
        pts=summarize(area,roles,calls,thresholds)
        same=summarize(area,roles,calls,base)
        # Also check whether either individual flight admits a joint R/P/density solution at any threshold.
        diagnostic={}
        for s in area:
            one={m:{s:z[s]} for m,z in calls.items()}
            ss,rr={s:area[s]},{s:roles[s]}
            own=select(ss,rr,one)
            diagnostic[s]=summarize(ss,rr,one,own)["models"]
        report["coasts"][coast]=dict(own_ne_thresholds=pts,fixed_full_thresholds=same,
                                     individual_flight_oracle_only=diagnostic)
    report["selected_on_original_ne"]=thresholds
    save(OUT/"results.json",report)
    print("Remove by flight",details,"thresholds",thresholds)


if __name__=="__main__":
    run()
