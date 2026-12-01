"""Audit geography and compare each readout against a no-pixel swath prior, inside date-by-swath cells."""
import argparse
from pathlib import Path
import numpy as np
from focus_inputs import HERE,NATIVE,TRAIN,CAL,TEST,DAYS,put,read
from transfer import SEEDS,ARMS,partitions,threshold,metrics

def group_auc(y,score,day,swath,eligible):
    numerator=0.;denom=0;roles=[0,0];cells={}
    for d in TEST:
        for sw in sorted(set(swath)):
            sel=eligible&(day==d)&(swath==sw)
            yy=y[sel].astype(bool);s=score[sel]
            npos=int(yy.sum());nneg=int((~yy).sum())
            if not npos or not nneg:continue
            diff=s[yy,None]-s[~yy][None,:]
            credit=int((diff>0).sum())+.5*int((diff==0).sum())
            pairs=npos*nneg
            cells[d+"/IW"+str(sw)]=dict(ship=npos,nonship=nneg,pairs=pairs,auc=float(credit/pairs))
            roles[0]+=npos;roles[1]+=nneg
            numerator+=credit;denom+=pairs
    return dict(auc=numerator/denom if denom else None,comparable_ship_nonship_pairs=denom,
                contributing_ships=roles[0],contributing_nonships=roles[1],by_date_and_subswath=cells)

def geographic(y,day,lat,lon,early,study):
    lat,lon=np.radians(lat),np.radians(lon)
    other=np.flatnonzero(early)
    dlat=lat[:,None]-lat[other];dlon=lon[:,None]-lon[other]
    ds=2*6371008.8*np.arcsin(np.sqrt(np.clip(np.sin(dlat/2)**2+np.cos(lat[:,None])*np.cos(lat[other])*np.sin(dlon/2)**2,0,1)))
    nearest=ds.min(axis=1)
    by={}
    for label,m in study.items():
        dd=ds[m];yy=y[m]
        counts={}
        for val,name in [(1,"ship"),(0,"explicit_nonship")]:
            q=(yy==val);same=(y[other]==val)
            counts[name]=dict(total=int(q.sum()),within_200m_of_any=int((dd[q].min(axis=1)<=200).sum()),
                within_200m_of_same_role=int((dd[q][:,same].min(axis=1)<=200).sum()),
                at_least_2100m_from_all=int((nearest[m][q]>=2100).sum()))
        by[label]=counts
    return nearest,by

def main(data):
    cache=data/HERE.name
    with np.load(cache/"paired.npz") as ours,np.load(data/NATIVE.name/"derived/cohort.npz") as orig:
        assert all(np.array_equal(ours[k],orig[k]) for k in ("key","y","day","lat","lon"))
        y,day=ours["y"],ours["day"];sw=orig["swath"]
        fit,cal,test,far=partitions(ours);lat,lon=ours["lat"],ours["lon"]
        assert np.array_equal(ours["rd"],orig["x"])
    assert np.array_equal(far,np.load(data/NATIVE.name/"derived/far.npy"))
    studies=dict(late_all=test,**{d:day==d for d in TEST})
    dist,geo=geographic(y,day,lat,lon,fit|cal,studies)
    assert np.array_equal(far,test&(dist>=2100))
    _,geo_train=geographic(y,day,lat,lon,fit,studies)
    put(HERE/"geography.json",dict(neighbours_of_training_or_calibration=geo,neighbours_of_training_only=geo_train,
          centre_distance_definition="spherical great circle distance; no verified persistent facility IDs"))
    prior=np.zeros(len(y));prior_counts={}
    for v in sorted(set(sw)):
        m=(sw==v)&fit
        assert m.any()
        prior[sw==v]=y[m].mean()
        prior_counts[str(v)]=dict(ship=int(y[m].sum()),nonship=int((y[m]==0).sum()),ship_fraction=float(y[m].mean()))
    with np.load(cache/"scores.npz") as raw,np.load(data/NATIVE.name/"derived/scores.npz") as bench:
        preds={k:raw[k] for k in raw.files}
        preds.update({k:bench[name] for k,name in (("rd_supervised","true"),("rd_shuffle_labels","within_date_permuted"),("power","power"))})
        preds["swath_train_fraction"]=prior
        for i in SEEDS:preds[f"rd_supervised_{i}"]=bench[f"true_{i}"]
    orig=read(NATIVE/"results.json")["results"]
    outputs={};scopes=dict(late_all=test,late_far=far,**{d:(day==d)&test for d in TEST})
    for name,score in preds.items():
        cut=threshold(y[cal],score[cal])
        rec={}
        for scope,m in scopes.items():
            r=metrics(y[m],score[m],cut)
            rec[scope]=dict(own_cal_aggregate=r,within_date_swath=group_auc(y,score,day,sw,m))
            if name=="swath_train_fraction" and rec[scope]["within_date_swath"]["auc"] is not None:
                assert rec[scope]["within_date_swath"]["auc"]==.5
            if name=="rd_supervised":
                orig_group={"late_all":"later","late_far":"later_far"}.get(scope,scope)
                assert r==orig["true"]["groups"][orig_group]
        outputs[name]=rec
    put(HERE/"stratified.json",dict(status="post-hoc input prior audit",prior_train_counts=prior_counts,methods=outputs))
    prev=read(HERE/"scores.json")
    checks=0
    for a in ARMS:
        score=preds[a]
        assert np.array_equal(score,np.asarray([preds[f"{a}_{s}"] for s in SEEDS],dtype="f8").mean(0))
        for m,scope in ((test,"later_all"),(far,"later_far")):
            old=prev[a][scope]["own_cal_cut"]
            want=outputs[a]["late_all" if scope=="later_all" else "late_far"]["own_cal_aggregate"]
            assert old==want;checks+=1
    put(HERE/"verification.json",dict(same_row_count_as_native_rd=len(y),same_binary_truth_and_input_as_native=True,
        late_geographic_separation_replayed=True,native_supervised_aggregate_metrics_exactly_replayed=True,
        three_seed_probabilities_averaged_before_scoring=True,pooled_and_far_summaries_independently_compared=checks,
        source_calibration_cut_picked_by_focused_labels_only=True))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);main(p.parse_args().data)

