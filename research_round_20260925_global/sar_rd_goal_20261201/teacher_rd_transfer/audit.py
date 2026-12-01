"""Recompute ranking and fixed-cut inclusions using the public evaluation register."""
from collections import Counter
import numpy as np
from sklearn.metrics import average_precision_score

from score_transfer import ROOT,LOCAL,OUT,TEST,MODELS,load_geometry,calls,mark_scene,reference_by_product,read,save
from prepare import TRAIN


def availability():
    data=read(LOCAL/"mapping.json")
    keys,order=data["keys"],data["permutation"]
    masks=[]
    targets=[]
    for k in keys:
        with np.load(LOCAL/"soft"/(k+".npz"),allow_pickle=False) as p:
            masks.append(p["valid"])
            targets.append(p["soft"])
    masks=np.stack(masks)
    targets=np.stack(targets)
    joint=masks&masks[order]
    report={}
    for name,seq in (("aligned",np.arange(len(keys))),("disjoint",order)):
        values=np.where(joint,targets[seq],0)
        report[name]=dict(valid_shared_cells=int(joint.sum()),charts_with_positive_soft_targets=int((values.max((1,2))>0).sum()),
                          positive_soft_target_cells=int((values>0).sum()),
                          cells_joint_score_above_100_over_255=int((values>100/255).sum()))
    return report


def run():
    fp,signal,scene,area,regions,pieces=load_geometry(TEST)
    truth=reference_by_product(fp/"source.csv",regions)[scene]
    ns=sum(k=="ship" for k,_ in truth)
    reported=read(OUT/"score_20200724.json")
    results={}
    for name in MODELS:
        points=calls(TEST,name,signal,regions,pieces)
        marks,_=mark_scene(truth,points)
        valid=[(v,int(kind=="tp")) for v,kind in marks if kind!="ignored"]
        scores,label=np.array(valid).T
        ap=float(average_precision_score(label,scores)*label.sum()/ns)
        compare=reported["models"][name]
        assert abs(ap-compare["geographic_event_average_precision"])<1e-12
        selected=compare["locked_source_alarm_count"]
        threshold=selected["threshold"]
        recomputed,_=mark_scene(truth,[p for p in points if p[0]>=threshold])
        assert dict(Counter(k for _,k in recomputed))==selected["breakdown"]
        results[name]=dict(sklearn_noninterpolated_AP_all_reference_denominator=ap,independent_prefix_counts_exact=True)
    prior=read(ROOT/"unsupervised_heatmap_bridge/rank_diagnostics.json")["days"][TEST]["unadapted"]
    assert abs(results["source_student"]["sklearn_noninterpolated_AP_all_reference_denominator"]-prior["average_precision"])<1e-12
    save(OUT/"audit.json",dict(train=TRAIN,test=TEST,soft_targets_after_shared_support=availability(),models=results,
                               earlier_source_student_ap_reproduced=True))


if __name__=="__main__":
    run()
