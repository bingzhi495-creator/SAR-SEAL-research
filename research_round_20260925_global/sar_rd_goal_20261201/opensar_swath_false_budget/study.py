"""Check frozen OpenSAR budget portability and exact post-hoc sub-swath routing bounds."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
INTAKE = PUBLIC / "opensar_2228_targeted_intake"
sys.path.insert(0, str(INTAKE))
import frozen_study as stream
from geojoin import load_join

REFERENCE = runpy.run_path(str(PUBLIC/"rd_disjoint_spectral_rank"/"study.py"))
HELPER = runpy.run_path(str(PUBLIC/"opensar_spectral_tail_holdout"/"study.py"))
PROTOCOL_HASH = "d3995ccc36be02b39d6f831e48461011f36e172e73583932d0aa372e9c1f787d"
PERCENTS = (1,3,5)
MODES = ("brightness","zero","average")


def tally(y, scores, cut):
    return HELPER["counts"](y,scores,cut) if cut is not None else None


def lock(y, s, scenes):
    groups = HELPER["group_values"](y,s,scenes)
    out = {}
    for p in PERCENTS:
        boundaries = []
        for label, scores in groups.values():
            negatives = np.sort(scores[label == 0])[::-1]
            boundaries.append(np.nextafter(negatives[(len(negatives)*p)//100],np.inf))
        out[str(p)] = float(max(boundaries))
    valid = []
    for cutoff in np.unique(s):
        counts = [tally(ys, ss, cutoff) for ys,ss in groups.values()]
        if all(k["tp"]*5>=4*k["ships"] and k["tp"]>=9*k["fp"] for k in counts):
            valid.append((sum(k["tp"] for k in counts),float(cutoff)))
    out["joint90_80"] = max(valid)[1] if valid else None
    return out


def offset_arms(values, y, sw):
    global_med = float(np.median(values[y==0]))
    out = {}
    for key in ("1","2","3"):
        a = values[(sw==key)&(y==0)]
        offset = (float(np.median(a))-global_med)*len(a)/(len(a)+20) if len(a) and key!="3" else 0.
        out[key] = {"train_explicit_nonship":len(a),"offset":offset,"calibrated":key!="3"}
    return out


def calibration(ref, models, project, data):
    train, _ = ref["training"](project,data)
    val, _ = ref["validation"](project)
    ty = np.array([r[2] for r in train])
    ts = np.array([r[1] for r in train])
    vy = np.array([r[2] for r in val])
    vs = np.array([r[1] for r in val])
    vn = np.array([r[0][-4:] for r in val])
    match_train = Counter(ty)=={1:265,0:86}
    match_val = Counter(vy)=={1:87,0:111}
    if not (match_train and match_val and not np.any((vs=="3")&(vy==0))
            and {r[0] for r in train}.isdisjoint({r[0] for r in val})
            and {r[0][-4:] for r in train+val}.isdisjoint(stream.study.SCENES)):
        raise ValueError("Author fit/validation/held-out split differs")
    cal = {}
    for name,(predict,original_cut,sig) in models.items():
        train_score = ref["score"](train,name,predict)
        val_score = ref["score"](val,name,predict)
        offsets = offset_arms(train_score,ty,ts)
        shifted = val_score - np.array([offsets[k]["offset"] for k in vs])
        items = {}
        for label,scores in (("global",val_score),("offset",shifted)):
            cuts = lock(vy,scores,vn)
            items[label] = {"cuts":cuts,
                            "by_scene":{g:{p:tally(y,s,t) for p,t in cuts.items()}
                                        for g,(y,s) in HELPER["group_values"](vy,scores,vn).items()}}
        cal[name] = {"model_sha256":sig,"legacy_original_cut":original_cut,
                     "offsets":offsets,"comparisons":items}
    n = {g:{k:{"ship":int(((vs==k)&(vn==g)&(vy==1)).sum()),
               "explicit_nonship":int(((vs==k)&(vn==g)&(vy==0)).sum())} for k in ("1","2","3")}
         for g in sorted(set(vn))}
    return {"protocol_sha256":PROTOCOL_HASH,"validation_mother_swath_counts":n,"models":cal}


def staircase(scores,y):
    t = {0:0}
    order = np.argsort(-scores,kind="stable")
    tp = fp = 0
    for i,j in enumerate(order):
        tp += int(y[j]==1)
        fp += int(y[j]==0)
        if i==len(order)-1 or scores[j] != scores[order[i+1]]:
            t[fp] = max(t.get(fp,0),tp)
    return t


def combine(a,b):
    out = {}
    for cost_a,count_a in a.items():
        for cost_b,count_b in b.items():
            cost = cost_a+cost_b
            out[cost]=max(out.get(cost,0),count_a+count_b)
    return out


def budget_record(frontier, npos, nneg):
    targets = {str(x):x for x in (0,1,3,5,10)}
    targets.update({f"{p}%":nneg*p//100 for p in (1,3,5,10)})
    required = (4*npos+4)//5
    viable = [(f,t) for f,t in frontier.items() if t>=required]
    joint = [(f,t) for f,t in viable if t>=9*f]
    return {"budget_highest_tp":{k:max((t for f,t in frontier.items() if f<=cap),default=0)
                                 for k,cap in targets.items()},
            "budget_absolute_fp":targets,"min_fp_at_80_recall":min((f for f,_ in viable),default=None),
            "target_80_recall":required,"can_reach_precision90_recall80":bool(joint),
            "best_80_recall_precision":max((t/(t+f) for f,t in viable if t+f>0),default=None)}


def group_limits(Y, sw, scores):
    grouping = {k:sw==k for k in ("1","2","3")}
    decomposed = {mode:{k:staircase(s[mask],Y[mask]) for k,mask in grouping.items()}
                  for mode,s in scores.items()}
    out = {}
    categor = {mode:list(by.values()) for mode,by in decomposed.items()}
    flexible = []
    for k in grouping:
        choices = {}
        for mode in MODES:
            for fp,tp in decomposed[mode][k].items():
                choices[fp] = max(choices.get(fp,0),tp)
        flexible.append(choices)
    categor["free_choice_of_model_and_threshold"] = flexible
    pos,neg = int((Y==1).sum()),int((Y==0).sum())
    for arm, pts in categor.items():
        result = {0:0}
        for pts_at_swath in pts:
            result = combine(result,pts_at_swath)
        out[arm] = budget_record(result,pos,neg)
        if arm != "free_choice_of_model_and_threshold":
            out[arm]["single_scene_threshold"] = budget_record(staircase(scores[arm],Y),pos,neg)
    return out


def measure(scene, records, center, ref, models, locked, prior):
    entries = list(records.values())
    y = np.array([row[1] for row in entries],dtype=int)
    swath = np.array([row[2].split("/")[0] for row in entries])
    features = [ref["feature_sets"](row[3][center:center+128],0.) for row in entries]
    result, original_score = {}, {}
    for name,(pred,legacy_cut,_) in models.items():
        baseline = pred(np.vstack([row[name] for row in features]))
        old_point = tally(y,baseline,legacy_cut)
        wanted = prior["local_scores"][scene]["all"][str(center)][name]["score"]
        if any(old_point[k]!=wanted[k] for k in ("ships","explicit_nonships","tp","fp")):
            raise ValueError("Original legacy operating point could not reproduce")
        original_score[name] = baseline
        settings = locked["models"][name]
        normalized = baseline-np.array([settings["offsets"][s]["offset"] for s in swath])
        rows = {}
        for k,s in (("global",baseline),("offset",normalized)):
            cuts = settings["comparisons"][k]["cuts"]
            curve = staircase(s,y)
            rows[k] = {"locked":{p:tally(y,s,t) for p,t in cuts.items()},
                       "by_selected_swath_5pct":
                       {j:tally(y[swath==j],s[swath==j],cuts["5"]) for j in ("1","2","3")},
                       "observed_single_cut_limits":budget_record(curve,int((y==1).sum()),int((y==0).sum()))}
        result[name]=rows
    return {"threshold_comparisons":result,"oracle_by_swath":group_limits(y,swath,original_score),
            "ships":int((y==1).sum()),"explicit_nonships":int((y==0).sum()),
            "selected_swath_populations": {j:{"ship":int(((y==1)&(swath==j)).sum()),
                                             "explicit_nonship":int(((y==0)&(swath==j)).sum())}
                                           for j in ("1","2","3")}}


def test(ref, incoming, models, locked):
    prior = json.loads((INTAKE/"frozen_receipt.json").read_bytes())
    lab, label_receipt = stream.study.COMMON["fetch"]("test_labels.tar.zst", stream.study.COMMON["LABEL_BYTES"])
    if label_receipt != prior["source_labels"]:
        raise ValueError("Physical test label archive changed")
    labels=stream.study.COMMON["read_labels"](lab)
    join=load_join(stream.study.input_csv(),test_labels=labels)
    print("Calibration and frozen model verified, replaying held-out public RD",flush=True)
    reader=stream.RangedDownload(prior["source_url"],stream.study.LIMIT)
    prefix=stream.study.CheckedPrefix(reader,stream.study.LIMIT)
    prefix.deadline=reader.deadline
    try:
        picked,_,decoder,n,total,stop=stream.collect(incoming,prefix,labels,join)
    finally:
        reader.close()
    proof=prefix.proof()
    chosen={g:{str(k):v for k,v in strata.items()} for g,strata in decoder.items()}
    if (n!=total or n!=220 or chosen!=prior["decoded"]
            or proof["prefix_sha256"]!=prior["prefix_sha256"]
            or proof["actual_compressed_bytes"]!=prior["actual_compressed_bytes"]):
        raise ValueError("The two full held-out physical inputs did not reproduce")
    results={name:{str(c):measure(name,entries["all"],c,ref,models,locked,prior)
                  for c in (0,1)} for name,entries in picked.items()}
    return proof | {"scenes":results,"decoded":chosen,"stopped":stop,"range_requests":reader.ranges_opened,
                    "range_retries":reader.retries,"physical_input_matched":True,
                    "training_updates_on_test":0,"formal_scored_water_km2":0}


def write(out,value,packed=False):
    layout={"separators":(",",":")} if packed else {"indent":2}
    out.write_text(json.dumps(value,sort_keys=True,allow_nan=False,**layout)+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for arg in ("project","data","output"):
        p.add_argument(arg,type=Path)
    p.add_argument("--calibrate-only",action="store_true")
    p.add_argument("--lock",type=Path)
    args=p.parse_args()
    if sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()!=PROTOCOL_HASH:
        raise ValueError("Fixed evaluation scope changed")
    ref,incoming,models,_=stream.fit(args.project,args.data)
    fixed=calibration(ref,models,args.project,args.data)
    if args.calibrate_only:
        write(args.output,fixed)
        print("Verified original fit and locked sub-swath adjustment",flush=True)
    else:
        if args.lock is None or json.loads(args.lock.read_bytes()) != fixed:
            raise ValueError("Earlier fixed calibration does not reproduce")
        observed=test(ref,incoming,models,fixed)
        observed["calibration_sha256"]=sha256(args.lock.read_bytes()).hexdigest()
        write(args.output,observed,packed=True)
        print("Reproduced complete source and all 12 original fixed operating points",flush=True)
