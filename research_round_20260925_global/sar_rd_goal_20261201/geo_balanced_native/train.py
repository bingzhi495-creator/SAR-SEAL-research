"""Train matched CNNs with unchanged image schedules and three negative-weight assignments."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from sites import DAYS,HERE,put,partitions
from fit_bags import schedules, SEEDS, Net
from fit import threshold,metrics
from train_pairs import stratified


def make_weights(pool, y, day, sw, plan, base, seed, n0):
    occurrences=np.bincount(plan.ravel(),minlength=len(y))
    allowed=np.isin(day,DAYS[:5])&(y==0)&((np.arange(len(y))<n0) if pool=="single" else True)
    extra=(np.arange(len(y))>=n0)
    rng=np.random.default_rng(47000+seed)
    shuffle=base.copy()
    groups=[]
    for key in sorted(set(zip(day[allowed],sw[allowed],extra[allowed]))):
        d,w,isextra=key
        m=allowed&(day==d)&(sw==w)&(extra==isextra)
        shuffle[m]=rng.permutation(base[m])
        groups.append(m)
    ret={};logs={}
    for arm,raw in (("uniform",np.ones(len(y))),("true",base),("permuted",shuffle)):
        v=raw.copy()
        err=0.
        for m in groups:
            total=occurrences[m].sum()
            if not total:continue
            v[m]*=total / np.dot(occurrences[m],v[m])
            err=max(err,abs(np.dot(occurrences[m],v[m])-total))
        assert err<1.e-9 and np.all(v[y==1]==1)
        take=allowed&(occurrences>0)
        repeated=allowed&(base<1)
        allslots=occurrences[allowed].sum()
        logs[arm]=dict(negative_slots=int(allslots),positive_slots=int(plan.size-allslots),
                       distinct_chips=int((occurrences>0).sum()),weight_range=[float(v[take].min()),float(v[take].max())],
                       weight_changed_chips=int((take & (np.abs(v-1)>1.e-9)).sum()),
                       negative_effective_weight_mass_on_repeated=float(np.dot(occurrences[repeated],v[repeated])),
                       max_stratum_total_mass_error=float(err),positive_weight_one=True,
                       no_assignment_difference_from_uniform=bool(np.allclose(v[take],1)))
        ret[arm]=v.astype("f4")
    assert np.array_equal(plan.shape,(120,32))
    return ret,logs


def run_fit(tx,target,img_rd,indices,seed,prior,weights,domain,cal):
    torch.manual_seed(seed)
    net=Net()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    w=torch.from_numpy(weights)
    pos=torch.tensor(prior)
    for batch in indices:
        loss=F.binary_cross_entropy_with_logits(net(tx[batch]),target[batch],pos_weight=pos,weight=w[batch])
        opt.zero_grad();loss.backward();opt.step()
    net.eval()
    def predict(t):
        with torch.inference_mode():
            return torch.cat([net(a).sigmoid() for a in t.split(64)]).numpy()
    rd=predict(img_rd)
    source_cal=rd[cal] if domain=="rd" else predict(tx[:len(cal)][cal])
    return rd,source_cal


def main(data):
    cache=data/HERE.name
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as z:
        z={k:z[k] for k in z.files}
    with np.load(data/"native_rd_bag_expansion/derived/extra.npz") as ex:
        ex={k:ex[k] for k in ex.files}
    with np.load(data/"native_rd_bag_sar_transfer/derived/source.npz") as source:
        early_source=~np.isin(z["day"],DAYS[7:])
        assert all(np.array_equal(z[k],source[k]) for k in ("day","key"))
        assert all(np.array_equal(z[k][early_source],source[k][early_source]) for k in ("swath","y"))
        assert all(np.array_equal(ex[k],source["extra_"+k]) for k in ("day","swath","key","y"))
        assert np.all(source["y"][~early_source]==-1)
        focus=np.concatenate((source["x"],source["extra_x"]))
    with np.load(cache/"weights.npz") as f:site={k:f[k] for k in f.files}
    with np.load(data/"native_rd_bag_expansion/derived/scores.npz") as f:base_rd={k:f[k] for k in f.files}
    with np.load(data/"native_rd_bag_sar_transfer/derived/held_scores.npz") as f:base_focus={k:f[k] for k in f.files}
    train,cal,late,far=partitions(z)
    day=np.r_[z["day"],ex["day"]];swath=np.r_[z["swath"],ex["swath"]]
    y=np.r_[z["y"],ex["y"]];n0=len(z["y"])
    truth=torch.from_numpy(y.astype("f4"))
    prior=float((z["y"][train]==0).sum()/z["y"][train].sum())
    rd=torch.from_numpy(np.concatenate((z["x"],ex["x"]))[:,None])
    views={"rd":rd,"focused":torch.from_numpy(focus[:,None])}
    images_rd=torch.from_numpy(z["x"][:,None])
    scores={};cal_scores={};audit={};reproduced={}
    for seed in SEEDS:
        draws,_=schedules(z,ex,seed)
        for pool in ("expanded","single"):
            weights,logs=make_weights(pool,y,day,swath,draws[pool],site[pool+"_raw"],seed,n0)
            audit[pool+"_"+str(seed)]=logs
            for source,view in views.items():
                for arm,w in weights.items():
                    name=f"{source}_{pool}_{arm}_{seed}"
                    sc,ref=run_fit(view,truth,images_rd,draws[pool],seed,prior,w,source,cal)
                    scores[name]=sc
                    cal_scores[name]=ref
                    if arm=="uniform":
                        base=(base_rd[f"{pool}_{seed}"][late] if source=="rd" else base_focus[f"rd_{pool}_{seed}"])
                        err=float(np.max(np.abs(base-sc[late])))
                        assert err<2.e-6,(name,err)
                        reproduced[name]=err
                    print(name,flush=True)
    reports={};cuts={}
    for pool in ("single","expanded"):
        close=site[pool+"_close"]
        scopes=dict(later=late,later_far=far,strict_far=site["strict_far"],near_training_negative=late&close,
                    outside_training_negative=late&~close,**{d:z["day"]==d for d in DAYS[7:]})
        for source in views:
            for arm in ("uniform","true","permuted"):
                top=f"{source}_{pool}_{arm}"
                names=[f"{top}_{s}" for s in SEEDS]
                scores[top]=np.mean([scores[k].astype("f8") for k in names],axis=0)
                cal_scores[top]=np.mean([cal_scores[k].astype("f8") for k in names],axis=0)
                for name in [top]+names:
                    cut=threshold(z["y"][cal],cal_scores[name])
                    cuts[name]=cut
                    result={}
                    for k,m in scopes.items():
                        result[k]=dict(metrics=metrics(z["y"][m],scores[name][m],cut),stratified=stratified(z,scores[name],m))
                    reports[name]=result
    np.savez_compressed(cache/"scores.npz",**scores)
    np.savez_compressed(cache/"calibration.npz",**cal_scores)
    put(HERE/"training.json",dict(by_seed_and_pool=audit,origin_late_uniform_score_max_diff=reproduced,
        seeds=SEEDS,number_of_fits=len(SEEDS)*2*2*3,cnn_parameters=sum(v.numel() for v in Net().parameters()),
        steps=120,batch=32,source_pos_weight=prior))
    put(HERE/"thresholds.json",cuts);put(HERE/"results.json",reports)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    main(parser.parse_args().data)

