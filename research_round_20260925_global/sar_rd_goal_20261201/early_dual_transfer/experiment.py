"""Fit two early power heads, lock thresholds on the original development sea, and transfer them unchanged."""
import argparse
from collections import Counter
from itertools import chain
from pathlib import Path
import sys
from types import SimpleNamespace

import joblib
import numpy as np
from shapely.geometry import shape
from shapely.prepared import prep

from admission import OUT, ROOT, admitted, load, save
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"polarimetric_rerank"))
from rerank_physics import FIELDS, amplitudes, ap, feature, fit, replace_scores, score, training_targets
from score_ground import curve, geocode, mark_scene, metrics, reference_by_product

PRIVATE = OUT/"private"
SINGLE = [i for i,f in enumerate(FIELDS) if i<3 or f.startswith("vh_")]
assert len(SINGLE)==7 and len(FIELDS)==13


def features(boxes, vv_dir, vh_dir):
    keys=sorted(boxes,key=int)
    dual,single,valid,valid_single,raw,owner=[],[],[],[],[],[]
    for k in keys:
        vv=amplitudes(vv_dir/(k+".npy"))
        vh=amplitudes(vh_dir/(k+".npy"))
        same_mask=np.array_equal(vv>0,vh>0)
        assert len(boxes[k]["boxes"])==len(boxes[k]["scores"])
        for b,s in zip(boxes[k]["boxes"],boxes[k]["scores"]):
            row,ok=feature(b,s,vv,vh)
            # VH summaries depend on the second image only when the two valid-pixel masks differ.
            vh_row,vh_ok=(row,ok) if same_mask else feature(b,s,vh,vh)
            dual.append(row)
            single.append([vh_row[i] for i in SINGLE])
            valid.append(ok)
            valid_single.append(vh_ok)
            raw.append(s)
            owner.append(k)
    data={"dual":(np.array(dual),np.array(valid)),"vh":(np.array(single),np.array(valid_single))}
    assert all(np.isfinite(x).all() for x,_ in data.values())
    return data,np.array(raw),np.array(owner),keys


def fit_heads():
    rec,admission=admitted()
    in_files=ROOT/"early_dual_inputs/private"
    engineer=load(in_files/"train_records.json")
    assert {r["id"]:r for r in rec}=={r["id"]:r for r in engineer}
    boxes=load(in_files/"train_boxes.json")
    assert set(boxes)=={r["id"] for r in rec}
    proj=ROOT/"power_rd_dual/private"
    data,original,owner,keys=features(boxes,proj/"images_vv_train",proj/"images_vh_train")
    roles=training_targets(rec,boxes)
    role=np.concatenate([roles[k] for k in keys])
    product={r["id"]:r["scene"] for r in rec}
    flight=np.array([product[k] for k in owner])
    counters={}
    diag={}
    for s in sorted(set(product.values())):
        held=flight==s
        counters[s]=dict(Counter(role[held]))
        sub=[r for r in rec if r["scene"]==s]
        subkeys=[k for k in keys if product[k]==s]
        diag[s]={"original":ap(sub,boxes)}
        for mode,(x,ok) in data.items():
            other=ok&~held
            counts=Counter(role[other])
            if not counts["ship"] or not counts["nonship"] or not counts["background"]+counts["duplicate"]:
                diag[s][mode]=None
                continue
            model=fit(x,role,other)
            pred=score(x[held],*model,original[held],ok[held])
            diag[s][mode]=ap(sub,replace_scores(subkeys,boxes,pred))
    models={mode:fit(x,role,ok) for mode,(x,ok) in data.items()}
    PRIVATE.mkdir(parents=True,exist_ok=True)
    joblib.dump(models,PRIVATE/"heads.joblib")
    save(OUT/"train.json",dict(seed=43,n_charts=len(keys),n_proposals=len(role),cohort=admission,
            all_roles=dict(Counter(role)),by_product_candidate_roles=counters,
            effective_roles={m:dict(Counter(role[ok&(role!="ignore")])) for m,(_,ok) in data.items()},
            invalid_rings={m:int((~ok).sum()) for m,(_,ok) in data.items()},leave_one_head_only_ap=diag,
            leave_one_training_scope="proposal generator trained on both flights; original-order targets used for weighted fit"))
    return models


def apply(models,original,vv,vh,output):
    boxes=load(original)
    data,raw,owners,keys=features(boxes,vv,vh)
    paths={"original":original}
    for mode,(x,ok) in data.items():
        values=score(x,*models[mode],raw,ok)
        paths[mode]=output/(mode+".json")
        save(paths[mode],replace_scores(keys,boxes,values))
    return paths,dict(charts=len(keys),candidate_count=len(raw),
                       invalid_rings={m:int((~v).sum()) for m,(_,v) in data.items()})


def spatial(paths,water,footprints,source,native):
    seas=load(water)["features"]
    area={v["properties"]["product"]:v["properties"]["area_km2"] for v in seas}
    regions={v["properties"]["product"]:prep(shape(v["geometry"])) for v in seas}
    pieces={str(v["properties"]["id"]):prep(shape(v["geometry"])) for v in load(footprints)["features"]}
    truth=reference_by_product(source,regions)
    roles={s:Counter(v[0] for v in ref) for s,ref in truth.items()}
    calls={}
    for mode,file in paths.items():
        args=SimpleNamespace(predictions=file,format="projected",validation=native,safe=ROOT/"engineering_local/safe_annotations")
        geo=geocode(args,regions,pieces,expected_charts=len(pieces))
        calls[mode]={s:mark_scene(truth[s],geo.get(s,[]))[0] for s in regions}
    return area,roles,calls


def select(area,roles,calls):
    t={}
    ships=sum(z["ship"] for z in roles.values())
    exposure=sum(area.values())
    for model,marked in calls.items():
        points=curve(list(chain.from_iterable(marked.values())),ships,exposure)
        first=next((v for v in points if v["recall"]>=.8),None)
        budget=[v for v in points if v["precision"] is not None and v["precision"]>=.9 and v["fp_per_1000_km2"]<=1]
        best=max(budget,key=lambda v:(v["recall"],v["threshold"])) if budget else None
        t[model]={k:(v["threshold"] if v else None) for k,v in (("first80",first),("best_budget",best))}
    return t


def summarize(area,roles,calls,thresholds):
    output={}
    total=sum(roles.values(),Counter())
    for model,t in thresholds.items():
        work={}
        for name,value in t.items():
            if value is None:
                work[name]=None
                continue
            by={s:Counter(k for score,k in rows if score>=value) for s,rows in calls[model].items()}
            all_counts=sum(by.values(),Counter())
            work[name]=dict(pooled=metrics(all_counts,total["ship"],sum(area.values()),value),
                by_product={s:metrics(z,roles[s]["ship"],area[s],value) for s,z in by.items()})
        output[model]=work
    return dict(models=output,references=dict(total),area_km2=sum(area.values()))


def lock():
    models=fit_heads()
    old=ROOT/"engineering_local"
    paths,roster=apply(models,ROOT/"early_disjoint/private/early.json",
        ROOT/"power_rd_dual/private/images_vv_val",ROOT/"power_rd_projection/private/ridge",PRIVATE/"calibration")
    assert roster["charts"]==311
    threshold=None
    results={}
    for name,water in (("ne","val_searchable_water.geojson"),("gshhg","val_water_gshhg_full.geojson")):
        layout=spatial(paths,old/water,old/"val_searchable.geojson",old/"SLCvalidation.csv",ROOT/"weak_ranking/val_private")
        if threshold is None:
            threshold=select(*layout)
            baseline=load(ROOT/"early_disjoint/early_ne.json")
            assert threshold["original"]=={k:baseline[k]["threshold"] if baseline[k] else None for k in ("first80","best_budget")}
            save(OUT/"locked_thresholds.json",threshold)
        results[name]=summarize(*layout,threshold)
    save(OUT/"original_development.json",dict(roster=roster,coasts=results))
    print("Locked",threshold,flush=True)


def transfer():
    t=load(OUT/"locked_thresholds.json")
    models=joblib.load(PRIVATE/"heads.joblib")
    bases=ROOT/"third_development_footprint"
    staged={}
    for row in load(bases/"expanded_admission.json")["products"]:
        s=row["product"]
        date=s.split("_")[5][:8]
        label=bases/row["folder"]/"private"
        signal=ROOT/"third_development_signal"/row["folder"]/"private"
        paths,roster=apply(models,signal/"early.json",ROOT/"early_dual_inputs/private/extra"/date/"vv",
                           signal/"images",PRIVATE/date)
        assert roster["charts"]==row["n_chips"]
        coasts={}
        for name in ("ne","gshhg"):
            layout=spatial(paths,label/f"water_{name}.geojson",label/"searchable.geojson",label/"source.csv",signal/"native")
            coasts[name]=summarize(*layout,t)
            prior=load(ROOT/"development_transfer"/f"{date}_{name}.json")["models"]["early94"]["locked_on_previous_two"]
            for k,p in prior.items():
                assert coasts[name]["models"]["original"][k]["pooled"]==p
        staged[date]=dict(roster=roster,coasts=coasts)
        save(OUT/(date+".json"),staged[date])
        print("Scored",date,flush=True)
    pooled={}
    for name in ("ne","gshhg"):
        area=sum(v["coasts"][name]["area_km2"] for v in staged.values())
        refs=sum((Counter(v["coasts"][name]["references"]) for v in staged.values()),Counter())
        mods={}
        for m,ts in t.items():
            mods[m]={}
            for k,cut in ts.items():
                if cut is None:
                    mods[m][k]=None
                    continue
                counts=sum((Counter(v["coasts"][name]["models"][m][k]["pooled"]["breakdown"])
                             for v in staged.values()),Counter())
                mods[m][k]=metrics(counts,refs["ship"],area,cut)
        pooled[name]=dict(models=mods,references=dict(refs),area_km2=area)
    save(OUT/"all_four.json",dict(coasts=pooled,n_charts=sum(r["roster"]["charts"] for r in staged.values()),
          n_candidates=sum(r["roster"]["candidate_count"] for r in staged.values()),history=False,
          independence="four additional development flights; final flights unscored"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("lock","transfer"))
    args=parser.parse_args()
    (lock if args.stage=="lock" else transfer)()
