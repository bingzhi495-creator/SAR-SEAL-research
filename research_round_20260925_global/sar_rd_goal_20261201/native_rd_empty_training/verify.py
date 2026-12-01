"""Recheck slot geometry, threshold locks, and paired held-set transitions without fitting."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import numpy as np
from train import HERE,DAYS,SEEDS,ARMS,save,source_data,empty_views


def main(data):
    cache=data/HERE.name
    _,yy,dates,sw,keys,plans,_=source_data(data)
    _,ed,ek,es,ef,ec=empty_views(data)
    ed,es=ed[ef],es[ef]
    ey=np.r_[yy,np.zeros(len(ed),int)]
    all_dates=np.r_[dates,ed];all_sw=np.r_[sw,es]
    schedules={}
    for seed in SEEDS:
        raw,empty,rep=[np.load(cache/f"{a}_{seed}_schedule.npy") for a in ARMS]
        assert np.array_equal(raw,plans[seed]) and raw.shape==(120,32)
        assert all(np.array_equal(all_dates[raw],all_dates[v]) and np.array_equal(ey[raw],ey[v]) and
                   np.array_equal(all_sw[raw],all_sw[v]) for v in (empty,rep))
        selected=empty>=len(yy)
        assert np.array_equal(raw[~selected],empty[~selected]) and np.array_equal(raw[~selected],rep[~selected])
        for e in set(empty[selected]):assert len(np.unique(rep[empty==e]))==1
        schedules[str(seed)]=dict(identical_slot_date_class_swath=True,known_positive_slots_identical=bool(np.array_equal(raw[ey[raw]==1],empty[ey[raw]==1])),
                                   independent_weak_slot_count=int(selected.sum()))
    outputs=json.loads((HERE/"results.json").read_text())
    lock_file=HERE/"calibration.json";locks=json.loads(lock_file.read_text())["models"]
    assert outputs["calibration_sha256"]==hashlib.sha256(lock_file.read_bytes()).hexdigest()
    with np.load(cache/"cal_scores.npz") as f:cal={k:f[k] for k in f.files}
    with np.load(cache/"held_scores.npz") as f:held={k:f[k] for k in f.files}
    y=held["true_y"];flag=held["flag"];grp=held["group"];kinds=held["kinds"];day=held["day"]
    c_y=cal["known_y"];n=len(c_y);c_flag=cal["flags"];check=0;decisions={}
    for k,row in outputs["rows"].items():
        s=held[k];cs=cal[k]
        for rule in ("image_only","image_and_history"):
            cut=locks[k][rule]["cutoff_known_only"]
            ok=~c_flag if rule=="image_and_history" else np.ones(len(c_flag),bool)
            # Strictly above the cutoff falls below 80%, including all ties reaches it.
            target=(4*int(c_y.sum())+4)//5
            values=cs[:n][ok[:n]&(c_y==1)]
            assert (values>cut).sum()<target<=(values>=cut).sum()
            assert cut==locks[k][rule]["cutoff_including_weak"]
            assert int((ok[n:]&(cs[n:]>=cut)).sum())==locks[k][rule]["with_weak"]["weak_empty_called"]
        img=s>=locks[k]["image_only"]["cutoff_known_only"]
        both=(s>=locks[k]["image_and_history"]["cutoff_known_only"])&~flag
        decisions[k]={"image_only":img,"image_and_history":both,"history_only":~flag}
        for d,r in row.items():
            dm=day==d if d!="pooled" else np.ones(len(day),bool)
            for g,v in r.items():
                sel=dm&{"all":np.ones(len(day),bool),"singles":grp=="single","multiple":grp=="multi","empty_water":grp=="weak_empty",
                       **{h:kinds==h for h in ("only_ships","mixed","only_nonships")}}[g]
                for lab,t in decisions[k].items():
                    wanted=v[lab]
                    tally=lambda a:int((sel&a).sum())
                    assert [wanted[q] for q in ("known_tp","known_fp","known_fn","known_tn","weak_empty_called")]==[
                        tally((y==1)&t),tally((y==0)&t),tally((y==1)&~t),tally((y==0)&~t),tally((y<0)&t)]
                    check+=1
    paired={}
    for arm in ("original","repeated_nonship"):
        comp={}
        for rule in ("image_only","image_and_history"):
            control=decisions[arm][rule];new=decisions["empty"][rule]
            comp[rule]={}
            for name,m in (("known_positive",y==1),("known_negative",y==0),("weak_empty",y<0),("mixed",kinds=="mixed")):
                comp[rule][name]=dict(changed_to_called=int((m&~control&new).sum()),
                    changed_to_not_called=int((m&control&~new).sum()),same_call=int((m&control&new).sum()),
                    same_no_call=int((m&~control&~new).sum()))
        paired["weak_background_vs_"+arm]=comp
    save(HERE/"verification.json",dict(schedules=schedules,reviewed_counts=check,paired_chip_transitions=paired,
        crop_count=len(y),known_positive_chips=int((y==1).sum()),known_negative_chips=int((y==0).sum()),
        no_registered_reference_chips=int((y<0).sum()),true_precision_including_empty=None))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    main(p.parse_args().data)

