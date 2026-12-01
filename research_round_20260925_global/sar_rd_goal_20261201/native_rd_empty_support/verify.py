"""Validate the paired schedules by a one-to-one mapping and independently replay the locked decisions."""
from argparse import ArgumentParser
from pathlib import Path
import json
import hashlib
import numpy as np

from quality import HERE,OLD
from fit_support import ARMS
from train import source_data,empty_views,DAYS,SEEDS,save


def main(data):
    cache=data/HERE.name
    x,y,d,s,key,original,_=source_data(data);n=len(y)
    _,ed,ek,es,tr,cal=empty_views(data)
    with np.load(cache/"support.npz") as q:quality=(q["safe"]>=.9)&(q["actual_nonzero"]>=.9)
    assert np.array_equal(quality[tr].sum(),84)
    checks={}
    for seed in SEEDS:
        a,b=(np.load(cache/f"{arm}_{seed}_schedule.npy") for arm in ARMS)
        old=np.load(data/OLD.name/f"empty_{seed}_schedule.npy")
        slots=(old>=n);aweak=(a>=n);bweak=(b>=n)
        assert np.array_equal(aweak,bweak) and not np.any(aweak&~slots)
        assert np.all(quality[tr][a[aweak]-n])
        assert np.array_equal(a[~aweak],original[seed][~aweak]) and np.array_equal(b[~aweak],original[seed][~aweak])
        pairs=set(zip(a[aweak]-n,b[bweak]-n))
        # The same event identity in one arm is coupled to exactly one identity in the other, in the same stratum.
        assert len(pairs)==len({i for i,j in pairs})==len({j for i,j in pairs})
        da=ed[tr];ss=es[tr]
        assert all((da[i],ss[i])==(da[j],ss[j]) for i,j in pairs)
        assert np.array_equal(da[a[aweak]-n],d[original[seed][aweak]]) and np.array_equal(ss[a[aweak]-n],s[original[seed][aweak]])
        checks[str(seed)]=dict(weak_slots=int(aweak.sum()),fallback=int((slots&~aweak).sum()),matched_repeated_identity_pairs=len(pairs),
            distinct_identity_common_to_both=len(set(a[aweak])&set(b[bweak])),same_physical_input_in_same_slot=int((a[aweak]==b[bweak]).sum()))
    with np.load(data/OLD.name/"held_scores.npz") as old:
        y,day,kinds,grp,flag=(old[k] for k in ("true_y","day","kinds","group","flag"))
    with np.load(cache/"held_scores.npz") as raw:outputs={k:raw[k] for k in raw.files}
    with np.load(cache/"calibration_scores.npz") as raw:cals={k:raw[k] for k in raw.files}
    locks=json.loads((HERE/"calibration.json").read_text())["models"]
    result=json.loads((HERE/"results.json").read_text())
    assert result["locked_calibration_sha256"]==hashlib.sha256((HERE/"calibration.json").read_bytes()).hexdigest()
    hold_cal=cals["known_y"];num=len(hold_cal);mask=cals["flag"]
    counts=0;cal_by={};pair_out={};decisions={}
    for name,sc in outputs.items():
        through={}
        for arm,use in (("image_only",np.ones(len(mask),bool)),("image_and_history",~mask)):
            positives=cals[name][:num][(hold_cal==1)&use[:num]]
            cutoff=sorted(positives,reverse=True)[57];rec=locks[name][arm]
            assert cutoff==rec["cutoff_known_only"]==rec["cutoff_including_weak"]
            through[arm]=(sc>=cutoff)&(np.ones(len(sc),bool) if arm=="image_only" else ~flag)
            if arm=="image_only":
                called=cals[name][num:]>=cutoff
                cal_by[name]={}
                for dd in DAYS[5:7]:
                    eligible=(ed[cal]==dd);high=quality[cal]
                    cal_by[name][dd]=dict(eligible=int(eligible.sum()),called=int((called&eligible).sum()),
                        high=int((high&eligible).sum()),high_called=int((called&high&eligible).sum()))
        through["history_only"]=~flag
        decisions[name]=through
        for dd,row in result["results"][name].items():
            date=day==dd if dd!="pooled" else np.ones(len(y),bool)
            for g,stat in row.items():
                m=date&{"all":np.ones(len(y),bool),"singles":grp=="single","multiple":grp=="multi","empty_water":grp=="weak_empty",
                    "mixed":kinds=="mixed","only_nonships":kinds=="only_nonships","only_ships":kinds=="only_ships"}[g]
                for a,p in through.items():
                    tt=stat[a];get=lambda t:int((m&t).sum())
                    assert [tt[x] for x in ("known_tp","known_fp","known_fn","known_tn","weak_empty_called")]==[
                        get((y==1)&p),get((y==0)&p),get((y==1)&~p),get((y==0)&~p),get((y<0)&p)]
                    counts+=1
    for arm in ("image_only","image_and_history"):
        high=decisions[ARMS[0]][arm];match=decisions[ARMS[1]][arm]
        pair_out[arm]={}
        for g,m in (("known_positive",y==1),("known_nonship",y==0),("reference_empty",y<0),("mixed",kinds=="mixed")):
            pair_out[arm][g]=dict(high_only=int((high&~match&m).sum()),matched_only=int((match&~high&m).sum()),
                                  both_call=int((high&match&m).sum()),neither_call=int((~high&~match&m).sum()))
    save(HERE/"verification.json",dict(schedules=checks,independent_held_scope_arm_rows=counts,
        focused_weak_calibration_by_date=cal_by,paired_ensemble_decisions=pair_out))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    main(p.parse_args().data)

