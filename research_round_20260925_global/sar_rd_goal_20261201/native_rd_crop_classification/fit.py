"""Same-batch controls on whole real Doppler x slant-range crops, with date-held-out evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch import nn
import torch.nn.functional as F

from prepare import DAYS

SEEDS = (23, 47, 89)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(1,8,3,padding=1), nn.ReLU(), nn.AvgPool2d(2),
            nn.Conv2d(8,16,3,padding=1), nn.ReLU(), nn.AvgPool2d(2), nn.Conv2d(16,24,3,padding=1), nn.ReLU())
        self.fc = nn.Linear(48,1)

    def forward(self, x):
        v = self.layers(x)
        return self.fc(torch.cat([v.mean((2,3)), v.amax((2,3))],1)).squeeze(1)


def partitions(z):
    day = z["day"]
    fit = np.isin(day, DAYS[:5])
    cal = np.isin(day, DAYS[5:7])
    test = np.isin(day, DAYS[7:])
    lat, lon = np.radians(z["lat"]), np.radians(z["lon"])
    xyz = np.column_stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)))*6371008.8
    d = cKDTree(xyz[fit | cal]).query(xyz)[0]
    arc = 2 * 6371008.8 * np.arcsin(np.clip(d / (2*6371008.8), 0, 1))
    return fit, cal, test, test & (arc >= 2100.)


def batches(train, seed):
    rng = np.random.default_rng(seed)
    return rng.choice(np.flatnonzero(train), size=(120,32), replace=True)


def fit_one(x, y, day, train, seed, shuffle):
    ys = y.copy()
    if shuffle:
        rng = np.random.default_rng(14119+seed)
        for d in DAYS[:5]:
            idx = np.flatnonzero(day == d)
            ys[idx] = rng.permutation(ys[idx])
    assert ys[train].sum() == y[train].sum()
    torch.manual_seed(seed)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.001)
    tensor = torch.from_numpy(x[:, None])
    targets = torch.from_numpy(ys.astype("f4"))
    posweight = torch.tensor(float((ys[train]==0).sum() / ys[train].sum()))
    net.train()
    for ix in batches(train,seed):
        loss = F.binary_cross_entropy_with_logits(net(tensor[ix]), targets[ix], pos_weight=posweight)
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.inference_mode():
        scores = torch.cat([net(t).sigmoid() for t in tensor.split(64)]).numpy()
    return scores


def threshold(y, scores):
    assert len(set(y)) == 2
    cuts = np.r_[np.nextafter(float(scores.max()), np.inf), np.unique(scores)[::-1]]
    pred = scores[None,:].astype("f8") >= cuts[:,None]
    values = .5*(pred[:,y==1].mean(1) + (~pred[:,y==0]).mean(1))
    return float(cuts[np.argmax(values)])


def metrics(y, scores, cut):
    y = np.asarray(y, dtype=bool)
    scores = np.asarray(scores, dtype="f8")
    use = scores >= cut
    tp, fp = int((use & y).sum()), int((use & ~y).sum())
    fn, tn = int((~use & y).sum()), int((~use & ~y).sum())
    m = dict(ship=int(y.sum()), nonship=int((~y).sum()), tp=tp, fp=fp, fn=fn, tn=tn,
        precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None,
        specificity=tn/(tn+fp) if tn+fp else None, prevalence=float(y.mean()) if len(y) else None)
    if y.any() and (~y).any():
        auc, ap = float(roc_auc_score(y,scores)), float(average_precision_score(y,scores))
        diff = scores[y,None]-scores[~y][None,:]
        assert abs(((diff>0).sum() + .5*(diff==0).sum())/diff.size - auc) < 1.e-12
        o = np.argsort(-scores,kind="stable")
        n = np.r_[np.flatnonzero(np.diff(scores[o])),len(o)-1]
        cumul = np.cumsum(y[o])[n]
        assert abs(np.sum(np.diff(np.r_[0,cumul])*cumul/(n+1))/y.sum() - ap) < 1.e-12
        m.update(auc=auc, ap=ap, balanced_accuracy=(m["recall"]+m["specificity"])/2)
    else:
        m.update(auc=None, ap=None, balanced_accuracy=None)
    return m


def evaluate(z, scores):
    train, cal, test, far = partitions(z)
    y, day = z["y"], z["day"]
    cut = threshold(y[cal], scores[cal])
    subsets = dict(train=train, calibration=cal, later=test, later_far=far)
    for d in DAYS:
        subsets[d] = day == d
        if d in DAYS[7:]:
            subsets[d+"_far"] = (day == d) & far
    return dict(calibrated_cut=cut, groups={k:metrics(y[m],scores[m],cut) for k,m in subsets.items()})


def main(cache, output):
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    with np.load(cache/"cohort.npz",allow_pickle=False) as z:
        x, y, day = z["x"],z["y"],z["day"]
        train,cal,test,far=partitions(z)
        np.save(cache/"far.npy", far)
        assert x.dtype == np.float32 and x.shape == (len(y),64,64) and set(y)=={0,1}
        all_scores={"power":z["power"]};results={}
        for route, scramble in [("true",False),("within_date_permuted",True)]:
            ss=[]
            for seed in SEEDS:
                score=fit_one(x,y,day,train,seed,scramble)
                all_scores[f"{route}_{seed}"]=score
                ss.append(score)
                print(route,seed,flush=True)
            all_scores[route]=np.mean(np.array(ss,dtype="f8"),axis=0)
        for k, score in all_scores.items():
            results[k]=evaluate(z,score)
        np.savez(cache/"scores.npz", **all_scores)
    report=dict(seeds=list(SEEDS),steps=120,batch=32,parameters=sum(p.numel() for p in Net().parameters()),
                results=results)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    main(a.cache,a.output)
