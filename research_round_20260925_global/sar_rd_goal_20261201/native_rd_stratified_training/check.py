"""Independent pair-count, operating-point, exposure and support checks on archive outputs."""
import argparse
import json
from pathlib import Path
import numpy as np


def check(cohort, scores, far_file, results, output):
    data=json.loads(results.read_text(encoding="utf8"))
    nchecked=0; maxerr=0.
    with np.load(cohort,allow_pickle=False) as z,np.load(scores,allow_pickle=False) as pred:
        day,sw,y=z["day"],z["swath"],z["y"]
        train=day<"20200701";cal=np.isin(day,["20200706","20200719"]);late=day>="20200724"
        far=np.load(far_file,allow_pickle=False)
        max_soft=0.;unrepeated_singletons=0
        for key,row in data["training"].items():
            assert row["cross_changed_group"]==row["within_pairs"]==120*16
            assert sum(row["fixed_null_pair_target"].values())==1920
            p=n=slots=singleton=0
            for d,w in sorted(set(zip(day[train],sw[train]))):
                g=row["group_support"][d+"_IW"+w]
                loc=(day==d)&(sw==w)
                a=int(y[loc].sum());b=int(loc.sum()-a)
                assert (a,b)==(g["ship"],g["nonship"])
                if a and b:
                    assert 0<g["pair_slots_per_seed"] and g["min_max_ship_exposures"][0] and g["min_max_nonship_exposures"][0]
                    p+=a;n+=b;slots+=g["pair_slots_per_seed"]
                    if b==1:
                        assert g["min_max_nonship_exposures"]==[g["pair_slots_per_seed"]]*2
                        singleton+=1
            assert (p,n,slots,singleton)==(200,66,1920,5)
            unrepeated_singletons=singleton
        for name,s in pred.items():
            s=s.astype("f8")
            r=data["results"][name]
            options=np.r_[np.nextafter(s[cal].max(),np.inf),np.unique(s[cal])[::-1]]
            val=[((s[cal&(y==1)]>=c).mean()+(s[cal&(y==0)]<c).mean())/2 for c in options]
            choice=float(options[np.argmax(val)])
            assert choice==r["calibrated_cut"]
            masks={"later":late,"later_far":far}
            masks.update({d:day==d for d in sorted(set(day[late]))})
            for k,m in masks.items():
                a,b=np.flatnonzero(m&(y==1)),np.flatnonzero(m&(y==0))
                hit=(day[a,None]==day[b][None,:])&(sw[a,None]==sw[b][None,:])
                d=s[a,None]-s[b][None,:]
                ref=((d[hit]>0).sum()+.5*(d[hit]==0).sum())/hit.sum()
                old=r["stratified"][k]
                assert hit.sum()==old["within_pairs"]
                maxerr=max(maxerr,abs(ref-old["auc_pair_weighted"]))
                logistic=s[m]>=choice;cls=y[m].astype(bool)
                out=[(logistic&cls).sum(),(logistic&~cls).sum(),(~logistic&cls).sum(),(~logistic&~cls).sum()]
                assert all(v==r["groups"][k][tag] for v,tag in zip(out,["tp","fp","fn","tn"]))
                nchecked+=1
        assert maxerr<1.e-12
        for stats in data["per_step_repairing_check"].values():
            assert stats["steps_abs_softplus_difference_above_1e_7"]>0
            max_soft=max(max_soft,stats["max_abs_softplus_difference"])
    output.write_text(json.dumps(dict(independent_rankings_and_confusion_counts=nchecked,max_auc_error=maxerr,
        training_groups_with_a_single_distinct_negative=unrepeated_singletons,all_negative_slots_crossed_groups=True,
        maximum_measured_abs_difference_of_nonlinear_pair_means=max_soft),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["cohort","scores","far","results","output"]:p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    check(a.cohort,a.scores,a.far,a.results,a.output)
