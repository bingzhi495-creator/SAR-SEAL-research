"""Recompute source-only cutoffs, date/swath rankings and confusion counts without model code."""
import argparse,json
from pathlib import Path
import numpy as np


def run(data,cache,pub,output):
    pub=pub.resolve()
    result=json.loads((pub/"results.json").read_text(encoding="utf8"))
    cuts=json.loads((pub/"thresholds.json").read_text(encoding="utf8"))["cuts"]
    measured=json.loads((pub/"training.json").read_text(encoding="utf8"))["exposures"]
    prior=json.loads((pub.parent/"native_rd_bag_expansion/results.json").read_text(encoding="utf8"))["training"]
    for name,obs in measured.items():
        route,seed=name.rsplit("_",1)
        ref=prior[seed][route]
        assert [obs[k] for k in ["trained_distinct_images","positive_slots","negative_slots","extra_slots"]]==[
            ref[k] for k in ["unique","ship_exposures","nonship_exposures","extra_exposures"]]
    with np.load(cache/"source.npz",allow_pickle=False) as src:
        assert np.all(src["y"][src["day"]>="20200724"]==-1) and np.all(src["swath"][src["day"]>="20200724"]=="")
        assert src["extra_x"].shape==(173,64,64) and src["extra_y"].sum()==127
    with np.load(cache/"focused_calibration.npz",allow_pickle=False) as a:
        y=a["y"]
        assert (int(y.sum()),len(y))==(72,79)
        for name,fixed in cuts.items():
            v=a[name].astype("f8")
            candidates=[np.nextafter(v.max(),np.inf),*sorted(set(v),reverse=True)]
            best=max(candidates,key=lambda c: (v[y==1]>=c).mean()+(v[y==0]<c).mean())
            assert best==fixed
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz",allow_pickle=False) as z:
        late=z["day"]>="20200724"
        day,sw,y=z["day"][late],z["swath"][late],z["y"][late]
    masks={"later":np.ones(len(day),bool),"later_far":np.load(data/"native_rd_crop_classification/derived/far.npy")[late],
           "far_all_training_events":np.load(data/"native_rd_bag_expansion/derived/far_all_training_events.npy")[late]}
    masks.update({d:day==d for d in sorted(set(day))})
    count=0;worst=0.
    with np.load(cache/"held_scores.npz",allow_pickle=False) as scores:
        for name,score in scores.items():
            r=result["results"][name];cut=cuts[name.split("_",1)[1]]
            assert cut==r["locked_focused_threshold"]
            for g,m in masks.items():
                a,b=np.flatnonzero(m&(y==1)),np.flatnonzero(m&(y==0))
                use=(day[a,None]==day[b])&(sw[a,None]==sw[b])
                d=(score[a,None]-score[b])[use]
                rank=((d>0).sum()+.5*(d==0).sum())/len(d)
                assert len(d)==r["stratified"][g]["within_pairs"]
                worst=max(worst,abs(rank-r["stratified"][g]["auc_pair_weighted"]))
                pred=score[m].astype("f8")>=cut;cls=y[m].astype(bool);t=r["groups"][g]
                assert [t[k] for k in ["tp","fp","fn","tn"]]==[(pred&cls).sum(),(pred&~cls).sum(),(~pred&cls).sum(),(~pred&~cls).sum()]
                count+=1
    assert worst<1.e-12
    output.write_text(json.dumps(dict(focused_source_thresholds_independently_reproduced=len(cuts),
        training_schedules_matching_previously_registered_exposure_counts=len(measured),
        target_labels_in_fitting_file=0,independently_checked_rankings_and_confusion_tables=count,
        maximum_stratified_auc_error=worst),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ["data","cache","public","output"]:p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.data,a.cache,a.public,a.output)
