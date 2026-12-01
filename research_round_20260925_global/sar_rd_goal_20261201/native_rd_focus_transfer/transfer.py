"""Distil a focused-SAR teacher into an independently applied native-RD encoder at crop level."""
import argparse
from collections import Counter
import copy
import hashlib
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from focus_inputs import HERE,NATIVE,TRAIN,CAL,TEST,DAYS,put
sys.path.insert(0,str(NATIVE))
from fit import Net,SEEDS,batches,partitions,threshold,metrics

ARMS=("sar_on_focus","sar_on_rd","true_pair","same_date","same_date_same_class")

def embedding(net,x):
    v=net.layers(x)
    pooled=torch.cat((v.mean((2,3)),v.amax((2,3))),1)
    return net.fc(pooled).squeeze(1),F.normalize(pooled,dim=1)

def weight_hash(net):
    h=hashlib.sha256()
    for k,v in net.state_dict().items():
        h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def train_teacher(focus,y,train,seed):
    torch.manual_seed(seed);net=Net()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    targets=torch.from_numpy(y.astype("f4"))
    pos=torch.tensor(float(np.count_nonzero(train&(y==0))/np.count_nonzero(train&(y==1))))
    for ix in batches(train,seed):
        logits=net(focus[ix])
        loss=F.binary_cross_entropy_with_logits(logits,targets[ix],pos_weight=pos)
        opt.zero_grad();loss.backward();opt.step()
    return net.eval()

def permutations(day,y,train,seed):
    good=np.zeros(len(day),bool)
    for d in TRAIN:
        for cl in (0,1):
            hit=(day==d)&(y==cl)&train
            if hit.sum()>=2:good|=hit
    assert not np.any(good&~train)
    target=np.arange(len(day))
    maps={"true_pair":target.copy()}
    rng=np.random.default_rng([20261203,609,seed])
    for arm in ("same_date","same_date_same_class"):
        ix=target.copy()
        for d in TRAIN:
            strata=(0,1) if arm=="same_date_same_class" else (None,)
            for cl in strata:
                rows=np.flatnonzero(good&(day==d)&((y==cl) if cl is not None else True))
                if len(rows)<2:continue
                rows=rng.permutation(rows)
                ix[rows]=np.roll(rows,1)
        assert np.all(ix[good]!=target[good]) and np.array_equal(np.sort(ix[good]),target[good]) and np.array_equal(day[ix[good]],day[good])
        if arm=="same_date_same_class":assert np.array_equal(y[ix[good]],y[good])
        maps[arm]=ix
    return good,maps

def distil(teacher,rd,targets,mapping,schedule):
    net=copy.deepcopy(teacher).train()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    assert weight_hash(net)==weight_hash(teacher)
    temp=2.
    for ix in schedule:
        logits,emb=embedding(net,rd[ix])
        target_logits,target_embed=(a[mapping[ix]] for a in targets)
        soft=F.binary_cross_entropy_with_logits(logits/temp,torch.sigmoid(target_logits/temp))*temp**2
        distance=(1-(emb*target_embed).sum(1)).mean()
        loss=soft+.25*distance
        opt.zero_grad();loss.backward();opt.step()
    return net.eval()

def predict(net,x):
    with torch.inference_mode():
        return torch.cat([net(part).sigmoid() for part in x.split(64)]).numpy()

def train_models(data):
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    cache=data/HERE.name
    with np.load(cache/"paired.npz") as z:
        y,day=z["y"],z["day"]
        train,cal,test,far=partitions(z)
        focus=torch.from_numpy(z["focused"][:,None]);rd=torch.from_numpy(z["rd"][:,None])
        with np.load(data/NATIVE.name/"derived/cohort.npz") as old:
            assert np.array_equal(old["key"],z["key"]) and np.array_equal(old["x"],z["rd"])
            assert all(np.array_equal(z[k],old[k]) for k in ("day","y","lat","lon"))
    assert np.array_equal(far,np.load(data/NATIVE.name/"derived/far.npy"))
    scores={};metadata={}
    for seed in SEEDS:
        model=train_teacher(focus,y,train,seed)
        frozen=weight_hash(model)
        scores[f"sar_on_focus_{seed}"]=predict(model,focus)
        scores[f"sar_on_rd_{seed}"]=predict(model,rd)
        # Unlabelled student sees only teacher outputs from training-day focused images.
        with torch.inference_mode():
            lg,em=embedding(model,focus[train])
        tlog=torch.zeros(len(y));tem=torch.zeros((len(y),48))
        tlog[train]=lg;tem[train]=em
        good,maps=permutations(day,y,train,seed)
        schedule=batches(good,seed)
        assert good[schedule].all() and train[schedule].all()
        meta={}
        for arm,mp in maps.items():
            net=distil(model,rd,(tlog,tem),mp,schedule)
            scores[f"{arm}_{seed}"]=predict(net,rd)
            meta[arm]=dict(distinct_rd_seen=len(np.unique(schedule)),teacher_label_mismatches_on_eligible=int((y[good]!=y[mp[good]]).sum()),
                 negative_pairs_changed=int((mp[good]!=np.flatnonzero(good)).sum()),
                 batch_sha256=hashlib.sha256(schedule.astype("<i8").tobytes()).hexdigest())
        assert frozen==weight_hash(model)
        metadata[seed]=dict(teacher_state_unchanged=True,teacher_parameters=sum(v.numel() for v in model.parameters()),
             trained_focused_rows=int(train.sum()),eligible_for_distillation=int(good.sum()),arms=meta)
        print("completed",seed,int(train.sum()),int(good.sum()),flush=True)
    for arm in ARMS:scores[arm]=np.asarray([scores[f"{arm}_{s}"] for s in SEEDS],dtype="f8").mean(0)
    np.savez_compressed(cache/"scores.npz",**scores)
    put(HERE/"training.json",dict(steps_teacher=120,steps_each_student=120,methods=metadata,
        target_labels_in_student_loss=0,teacher_outputs_computed_for_student_on_training_dates_only=True))

def score_results(data):
    cache=data/HERE.name
    with np.load(cache/"paired.npz") as z,np.load(cache/"scores.npz") as estimates:
        fit,cal,test,far=partitions(z);y=z["y"];day=z["day"]
        groups={"early_fit":fit,"early_calibration":cal,"later_all":test,"later_far":far}
        groups.update({d:day==d for d in DAYS})
        groups.update({d+"_far":far&(day==d) for d in TEST})
        outputs={};locks={}
        for key in estimates:
            score=estimates[key]
            suffix=key[key.rfind("_")+1:]
            src="sar_on_focus"+("_"+suffix if suffix.isdigit() else "")
            focus_cut=threshold(y[cal],estimates[src][cal])
            measured_cut=threshold(y[cal],score[cal])
            locks[key]=dict(focused_only=focus_cut,own_view_labelled_cal=measured_cut)
            outputs[key]={}
            for label,mask in groups.items():
                outputs[key][label]=dict(source_cut=metrics(y[mask],score[mask],focus_cut),
                                      own_cal_cut=metrics(y[mask],score[mask],measured_cut))
        put(HERE/"thresholds.json",locks);put(HERE/"scores.json",outputs)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);arg=p.parse_args()
    train_models(arg.data);score_results(arg.data)

