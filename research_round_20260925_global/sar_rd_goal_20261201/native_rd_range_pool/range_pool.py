"""Compare uniform and selective pooling across physical axes of native full-aperture RD power."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
TRAIN = ("20200407","20200421","20200511","20200514","20200630")
CAL = ("20200706","20200719")
TEST = ("20200724","20200824","20200910")
SEEDS = (23,47,89)
ARMS = ("mean_range","select_range","select_frequency","shuffle_range")


class PatchModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,12,5,padding=2), nn.GroupNorm(3,12), nn.ReLU(), nn.AvgPool2d(2),
            nn.Conv2d(12,20,3,padding=1), nn.GroupNorm(4,20), nn.ReLU(), nn.AvgPool2d(2),
            nn.Conv2d(20,16,3,padding=1), nn.GroupNorm(4,16), nn.ReLU())
        self.band_score = nn.Conv1d(32,1,3,padding=1)

    def forward(self, x, arm):
        features = self.features(x)
        dim = 3 if arm.endswith("frequency") else 2
        bands = torch.cat((features.mean(dim),features.amax(dim)),dim=1)
        scores = self.band_score(bands).squeeze(1)
        if arm.startswith("mean_"):
            return scores.mean(-1)
        return (torch.logsumexp(2.5*scores,dim=-1)-math.log(scores.shape[-1]))/2.5


def save(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


def cutoff(y, scores):
    pos, neg = sum(y==1), sum(y==0)
    assert pos and neg
    thresholds = np.r_[np.nextafter(max(scores),np.inf),np.unique(scores)[::-1]]
    # This integer quantity is proportional to balanced accuracy at every candidate threshold.
    objective = [sum((scores>=t)&(y==1))*neg+sum((scores<t)&(y==0))*pos for t in thresholds]
    return float(thresholds[np.argmax(objective)])


def metrics(y, s, t):
    positive = y == 1
    tp = int(np.sum(positive & (s>=t)))
    fp = int(np.sum(~positive & (s>=t)))
    p,n = int(sum(positive)),int(sum(~positive))
    auc = ap = None
    if p and n:
        pair = s[positive,None]-s[None,~positive]
        auc = float(((pair>0)+.5*(pair==0)).mean())
        assert abs(auc-roc_auc_score(y,s))<1e-12
        ap = sum((sum((s==v)&positive)/p)*(sum((s>=v)&positive)/sum(s>=v)) for v in np.unique(s)[::-1])
        assert abs(ap-average_precision_score(y,s))<1e-12
    return dict(ship=p,nonship=n,tp=tp,fp=fp,fn=p-tp,tn=n-fp,precision=tp/(tp+fp) if tp+fp else None,
        recall=tp/p if p else None,balanced_accuracy=.5*(tp/p+(n-fp)/n) if p and n else None,auc=auc,ap=ap)


@torch.inference_mode()
def predict(model,x,arm):
    if not len(x):return np.empty(0)
    return torch.cat([model(batch,arm).sigmoid() for batch in x.split(64)]).numpy().astype("f8")


def fit(cache,cohort,arms,suffix):
    day,y = cohort["day"],cohort["y"].astype(int)
    tr,ca = np.isin(day,TRAIN),np.isin(day,CAL)
    assert set(day[tr])==set(TRAIN) and set(day[ca])==set(CAL)
    values = cohort["x"]
    x = torch.from_numpy(values[tr]).float().unsqueeze(1)
    xc = torch.from_numpy(values[ca]).float().unsqueeze(1)
    labels = y[tr]
    weights = torch.tensor([len(labels)/(2*sum(labels==k)) for k in (0,1)],dtype=torch.float32)
    seeds,calibration = {},{a:[] for a in arms}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        batches = rng.integers(0,len(labels),size=(120,32))
        permuted = labels.copy()
        for date in TRAIN:
            idx = np.where(day[tr]==date)[0]
            permuted[idx] = labels[rng.permutation(idx)]
        seeds[seed] = dict(changed_labels=int(sum(labels!=permuted)),trained={})
        for arm in arms:
            torch.manual_seed(seed)
            model = PatchModel()
            opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
            source = torch.from_numpy(permuted if arm.startswith("shuffle_") else labels)
            loss_values = []
            for i in batches:
                opt.zero_grad()
                target = source[i]
                logits = model(x[i],arm)
                l = F.binary_cross_entropy_with_logits(logits,target.float(),weight=weights[target])
                l.backward()
                opt.step()
                loss_values.append(l.item())
            model.eval()
            torch.save(model.state_dict(),cache/f"{arm}_{seed}.pt")
            p = predict(model,xc,arm)
            seeds[seed]["trained"][arm] = dict(first16=float(np.mean(loss_values[:16])),last16=float(np.mean(loss_values[-16:])),
                                             threshold=cutoff(y[ca],p))
            calibration[arm].append(p)
            print(seed,arm,flush=True)
    locks = {}
    for arm,arr in calibration.items():
        pred = np.mean(arr,axis=0)
        t = cutoff(y[ca],pred)
        locks[arm] = dict(threshold=t,calibration=metrics(y[ca],pred,t))
    save(HERE/f"calibration{suffix}.json",dict(seeds=seeds,ensemble=locks,
         trained_class_counts=np.bincount(labels,minlength=2).tolist(),parameters=sum(p.numel() for p in PatchModel().parameters())))


def evaluate(cache,cohort,arms,suffix):
    day,y = cohort["day"],cohort["y"].astype(int)
    use = np.isin(day,TEST)
    seen = np.isin(day,TRAIN+CAL)
    radlat,radlon = np.deg2rad(cohort["lat"]),np.deg2rad(cohort["lon"])
    points = 6371008.8*np.stack([np.cos(radlat)*np.cos(radlon),np.cos(radlat)*np.sin(radlon),np.sin(radlat)],axis=-1)
    d = cKDTree(points[seen]).query(points[use])[0]
    x = torch.from_numpy(cohort["x"][use]).float().unsqueeze(1)
    assert tuple(x.shape[1:])==(1,64,64)
    y = y[use]
    sub = {date:day[use]==date for date in TEST}
    sub.update(pooled=np.ones(len(x),bool),separated_2100m=d>=2100)
    locks = json.loads((HERE/f"calibration{suffix}.json").read_bytes())
    scores = {}
    aggregate = {}
    for arm in arms:
        arr = []
        t = locks["ensemble"][arm]["threshold"]
        per_seed = {}
        for seed in SEEDS:
            model=PatchModel()
            model.load_state_dict(torch.load(cache/f"{arm}_{seed}.pt",map_location="cpu",weights_only=True))
            p=predict(model.eval(),x,arm)
            arr.append(p)
            single=locks["seeds"][str(seed)]["trained"][arm]["threshold"]
            per_seed[seed]={k:metrics(y[m],p[m],single) for k,m in sub.items()}
        mean=np.mean(arr,axis=0)
        aggregate[arm] = mean
        scores[arm]=dict(seeds=per_seed,ensemble={k:metrics(y[m],mean[m],t) for k,m in sub.items()})
    np.savez_compressed(cache/f"scores{suffix}.npz",**aggregate)
    save(HERE/f"results{suffix}.json",dict(models=scores,independent_pairwise_auc_and_tiegroup_ap=True,
        frozen_threshold_source="two July development dates",formal_confirmation_used=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","evaluate"))
    p.add_argument("data",type=Path)
    p.add_argument("--frequency-controls", action="store_true")
    a=p.parse_args()
    cache=a.data/HERE.name
    cache.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    arms = ("mean_frequency","shuffle_frequency") if a.frequency_controls else ARMS
    suffix = "_frequency_controls" if a.frequency_controls else ""
    with np.load(a.data/"native_rd_crop_classification/derived/cohort.npz") as cohort:
        (fit if a.stage=="fit" else evaluate)(cache,cohort,arms,suffix)
