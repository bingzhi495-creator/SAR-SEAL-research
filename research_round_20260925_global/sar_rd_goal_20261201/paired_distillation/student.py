"""Train matched RD-only students with labels, paired SLC logits or shuffled SLC logits."""
from collections import defaultdict
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score,roc_auc_score
import torch
from torch import nn
import torch.nn.functional as F

OUT=Path(__file__).resolve().parent
DATA=OUT/"private"
SEEDS=(17,43,71)
MODES=("labels","paired","shuffled")


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(3,16,5,stride=2,padding=2),nn.GroupNorm(4,16),nn.GELU(),
            nn.Conv2d(16,32,3,stride=2,padding=1),nn.GroupNorm(4,32),nn.GELU(),nn.AvgPool2d(4),
            nn.Flatten(),nn.Linear(384,64),nn.GELU(),nn.Linear(64,1))

    def forward(self,x):
        return self.encoder(x).flatten()


def measure(y,p):
    return dict(ship_ap=float(average_precision_score(y,p)),nonship_ap=float(average_precision_score(1-y,1-p)),
        auroc=float(roc_auc_score(y,p)),ship_prevalence=float(np.mean(y)),n=len(y),
        nonship_ranks_with_1_most_ship_like=sorted(rankdata(-p,method="average")[y==0].tolist()))


def batches(y,seed):
    rng=np.random.default_rng(seed)
    pos,neg=np.flatnonzero(y==1),np.flatnonzero(y==0)
    return np.stack([rng.permutation(np.r_[rng.choice(pos,16,replace=True),rng.choice(neg,16,replace=True)]) for _ in range(150)])


def shuffle(rows,seed):
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[r["scene"],r["y"]].append(i)
    rng=np.random.default_rng(seed)
    ids=np.arange(len(rows))
    for values in groups.values():
        a=rng.permutation(values)
        ids[a]=np.roll(a,1)
    return ids


def main(readout):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    def data(name):
        return torch.from_numpy(np.load(DATA/(name+".npy"),allow_pickle=False)).to(device,dtype=torch.float32)
    x,xv,xb=data("train"),data("july06"),data("blind_windows")
    teacher=data("frozen_roi_oof_logits" if readout else "teacher_train_logits")
    rows=json.loads((DATA/"train_events.json").read_text())
    held=json.loads((DATA/"july06_events.json").read_text())
    labels=np.array([v["y"] for v in rows])
    truth=np.array([v["y"] for v in held])
    y=torch.tensor(labels,device=device,dtype=torch.float32)
    assert len(x)==len(y)==len(teacher) and len(xv)==len(truth)
    assert set(labels)=={0,1} and set(truth)=={0,1}
    all_pred=defaultdict(list)
    per_seed={}
    for seed in SEEDS:
        plan=torch.as_tensor(batches(labels,seed),device=device)
        index=shuffle(rows,seed)
        pair=torch.sigmoid(teacher/2)
        remap=pair[torch.as_tensor(index,device=device)]
        results={}
        for mode in MODES:
            torch.manual_seed(seed)
            net=Student().to(device)
            nparams=sum(v.numel() for v in net.parameters())
            opt=torch.optim.AdamW(net.parameters(),lr=1e-3)
            for indices in plan:
                logits=net(x[indices])
                hard=F.binary_cross_entropy_with_logits(logits,y[indices])
                loss=hard
                if mode!="labels":
                    target=pair if mode=="paired" else remap
                    soft=4*F.binary_cross_entropy_with_logits(logits/2,target[indices])
                    loss=.75*hard+.25*soft
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            net.eval()
            with torch.inference_mode():
                for name,tensors in (("event",xv),("blind",xb)):
                    pred=torch.cat([torch.sigmoid(net(z)) for z in tensors.split(128)]).cpu().numpy()
                    all_pred[mode+"_"+name].append(pred)
            results[mode]=measure(truth,all_pred[mode+"_event"][-1])
        per_seed[seed]=dict(results=results,shuffled_event_fraction=float(np.mean(index!=np.arange(len(rows)))))
    ensemble={m:measure(truth,np.mean(all_pred[m+"_event"],axis=0)) for m in MODES}
    for tag in all_pred:
        all_pred[tag]=np.stack(all_pred[tag])
    destination=OUT/"readout" if readout else OUT
    destination.mkdir(exist_ok=True)
    name="readout_student_scores.npz" if readout else "student_scores.npz"
    if readout:
        with np.load(DATA/"student_scores.npz",allow_pickle=False) as prior:
            for key in ("labels_event","labels_blind"):
                assert np.array_equal(all_pred[key],prior[key])
    np.savez(DATA/name,**all_pred)
    teacher_np=torch.sigmoid(teacher).cpu().numpy()
    teacher_report=measure(labels,teacher_np)
    teacher_report.pop("nonship_ranks_with_1_most_ship_like")
    out=dict(seeds=SEEDS,updates=150,batch=32,student_parameters=nparams,distill_temperature=2,
        soft_loss_weight=.25,constant_event_baseline=measure(truth,np.full(len(truth),.5)),
        training_teacher_only=teacher_report,held_ensemble=ensemble,held_by_seed=per_seed,torch_version=torch.__version__)
    (destination/"event_results.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print("Events held",len(truth),"parameters",nparams,"ensemble",ensemble,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--readout",action="store_true")
    main(cli.parse_args().readout)
