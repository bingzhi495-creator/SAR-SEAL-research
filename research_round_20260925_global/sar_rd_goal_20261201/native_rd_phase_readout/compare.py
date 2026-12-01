"""Match the published one-channel CNN, adding an equally initialized two-channel readout in all arms."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from features import HERE,PRIOR,save
import fit

ARMS=("observed","random","zero")


class PhaseNet(fit.Net):
    def __init__(self):
        super().__init__()
        self.phase=nn.Conv2d(2,8,3,padding=1,bias=False)
        nn.init.zeros_(self.phase.weight)

    def forward(self,x,q):
        v=self.layers[0](x)+self.phase(q)
        v=self.layers[1:](v)
        return self.fc(torch.cat((v.mean((2,3)),v.amax((2,3))),1)).squeeze(1)


def classify(net,x,q,indices):
    with torch.inference_mode():
        return torch.cat([net(x[t],q[t]).sigmoid() for t in np.array_split(indices,max(1,int(np.ceil(len(indices)/64))))]).numpy()


def train(data):
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    cache=data/HERE.name
    prior=data/PRIOR.name/"derived"
    with np.load(prior/"cohort.npz") as cohort,np.load(cache/"fields.npz") as fields:
        assert np.array_equal(fields["key"],cohort["key"])
        masks=fit.partitions(cohort)
        y=cohort["y"];x=torch.from_numpy(cohort["x"][:,None])
        train_mask,cal=masks[:2]
        early=np.flatnonzero(train_mask|cal)
        q={a:torch.from_numpy(fields[a]) for a in ARMS[:2]}
        q["zero"]=torch.zeros_like(q["observed"])
        yt=torch.from_numpy(y.astype("f4"))
        weight=torch.tensor(float((y[train_mask]==0).sum()/y[train_mask].sum()))
        calibration={};scores={};trained={}
        with np.load(prior/"scores.npz") as old:
            for a in ARMS:
                trained[a]={}
                for seed in fit.SEEDS:
                    torch.manual_seed(seed)
                    model=PhaseNet()
                    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
                    losses=[]
                    for ix in fit.batches(train_mask,seed):
                        logits=model(x[ix],q[a][ix])
                        loss=F.binary_cross_entropy_with_logits(logits,yt[ix],pos_weight=weight)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                        losses.append(loss.item())
                    opt.zero_grad()
                    model.eval();torch.save(model.state_dict(),cache/f"{a}_{seed}.pt")
                    score=classify(model,x,q[a],early)
                    scores[f"{a}_{seed}"]=score
                    trained[a][seed]=dict(first10_loss=float(np.mean(losses[:10])),last10_loss=float(np.mean(losses[-10:])),
                        phase_kernel_norm=float(model.phase.weight.detach().norm()))
                    if a=="zero":
                        assert trained[a][seed]["phase_kernel_norm"]==0
                        delta=float(np.max(abs(score-old[f"true_{seed}"][early])))
                        trained[a][seed]["max_early_old_power_score_delta"]=delta
                        assert delta<3e-6
                    print(a,seed,flush=True)
                scores[a]=np.mean([scores[f"{a}_{seed}"] for seed in fit.SEEDS],axis=0,dtype="f8")
        for name,s in scores.items():
            t=fit.threshold(y[cal],s[cal[early]])
            calibration[name]=dict(cut=t,calibration=fit.metrics(y[cal],s[cal[early]],t),
                                   training=fit.metrics(y[train_mask],s[train_mask[early]],t))
        np.savez_compressed(cache/"early_scores.npz",**scores)
        save(HERE/"training.json",dict(old_parameters=sum(t.numel() for t in fit.Net().parameters()),
            comparable_parameters=sum(t.numel() for t in model.parameters()),by_arm=trained,
            seeds=fit.SEEDS,steps=120,batch=32))
        save(HERE/"thresholds.json",calibration)


def strata(y,s,day,swath,mask):
    total=credit=0
    groups=[]
    for d in sorted(set(day[mask])):
        for w in sorted(set(swath)):
            subset=mask&(day==d)&(swath==w)
            a=s[subset&(y==1)];b=s[subset&(y==0)]
            n=len(a)*len(b)
            if n:
                v=a[:,None]-b
                gain=float(np.count_nonzero(v>0)+.5*np.count_nonzero(v==0))
                total+=n;credit+=gain
            groups.append(dict(day=d,swath=str(w),ships=len(a),nonships=len(b),pairs=n,
                               auc=gain/n if n else None))
    return dict(positive_negative_pairs=total,weighted_auc=credit/total if total else None,groups=groups)


def score(data):
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    locks=json.loads((HERE/"thresholds.json").read_bytes())
    olddir=data/PRIOR.name/"derived";cache=data/HERE.name
    with np.load(olddir/"cohort.npz") as cohort,np.load(cache/"fields.npz") as fields:
        assert np.array_equal(cohort["key"],fields["key"])
        fitmask,cal,test,far=fit.partitions(cohort)
        assert np.array_equal(np.load(olddir/"far.npy"),far)
        y=cohort["y"];day=cohort["day"];sw=cohort["swath"]
        x=torch.from_numpy(cohort["x"][:,None]);early=np.flatnonzero(fitmask|cal);late=np.flatnonzero(test)
        scores={}
        with np.load(cache/"early_scores.npz") as frozen:
            for a in ARMS:
                q=torch.from_numpy(fields[a]) if a!="zero" else torch.zeros((len(y),2,64,64))
                for seed in fit.SEEDS:
                    name=f"{a}_{seed}";net=PhaseNet()
                    net.load_state_dict(torch.load(cache/f"{a}_{seed}.pt",weights_only=True,map_location="cpu"))
                    v=np.empty(len(y),dtype="f4");v[early]=frozen[name]
                    v[late]=classify(net.eval(),x,q,late)
                    scores[name]=v
                scores[a]=np.mean([scores[f"{a}_{seed}"] for seed in fit.SEEDS],axis=0,dtype="f8")
                assert np.array_equal(scores[a][early],frozen[a])
        prior=json.loads((PRIOR/"results.json").read_bytes())["results"]
        with np.load(olddir/"scores.npz") as z:
            scores["original_power"]=z["true"]
            locks["original_power"]=dict(cut=prior["true"]["calibrated_cut"])
            max_error={str(seed):float(np.max(abs(z[f"true_{seed}"]-scores[f"zero_{seed}"]))) for seed in fit.SEEDS}
            assert max(max_error.values())<3e-6
        masks={"training":fitmask,"calibration":cal,"later":test,"later_far":far}
        masks.update({d:day==d for d in fit.DAYS})
        masks.update({d+"_far":(day==d)&far for d in fit.DAYS[-3:]})
        results={}
        for name,v in scores.items():
            cut=locks[name]["cut"]
            m={k:fit.metrics(y[mask],v[mask],cut) for k,mask in masks.items()}
            st={k:strata(y,v,day,sw,masks[k]) for k in ("later","later_far",*fit.DAYS[-3:])}
            assert st["later"]["positive_negative_pairs"]==672
            results[name]=dict(cut=cut,groups=m,within_date_swath=st)
        np.savez_compressed(cache/"scores.npz",**scores)
        save(HERE/"results.json",dict(models=results,later_dates=fit.DAYS[-3:],max_all_score_difference_to_original_power=max_error,
            note="Retrospective native full-crop classification on a unique published reference."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("train","score"));p.add_argument("data",type=Path)
    a=p.parse_args();(train if a.stage=="train" else score)(a.data)
