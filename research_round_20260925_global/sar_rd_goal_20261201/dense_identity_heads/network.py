"""Two equal-capacity dense outputs for known-object localisation and ship identity."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from identity_data import HERE,POLAR,EARLY,SEEDS,ARMS,WIN,PAD,adapt,get,put,schedule,shuffle_labels
from train_scan import model as dual_source_model


class IdentityDetector(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.body=base.net[:-1]
        self.object_center=base.net[-1]
        self.identity=nn.Conv2d(self.object_center.in_channels,1,1)
        nn.init.zeros_(self.identity.weight)
        nn.init.zeros_(self.identity.bias)

    def forward(self,x):
        feat=self.body(x)
        return self.object_center(feat),self.identity(feat)


def make_model(data,seed):
    torch.manual_seed(seed)
    _,base=dual_source_model(data,seed,torch)
    return IdentityDetector(base)


def load_trained(data,arm,seed,device="cuda"):
    """Return centre and identity logits; input order VH,VV on the admitted 20 m grid."""
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError("Unregistered model or seed")
    net=make_model(Path(data),seed)
    state=torch.load(Path(data)/HERE.name/f"{arm}_{seed}.pt",map_location="cpu",weights_only=True)
    net.load_state_dict(state)
    return net.to(device).eval()


def ship_score(object_logit,identity_logit,with_identity=True):
    score=F.logsigmoid(object_logit)
    return score+F.logsigmoid(identity_logit) if with_identity else score


def fingerprint(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train(data):
    adapt.gpu_setup()
    ds=[]
    for day in EARLY:
        with np.load(data/"dense_polar_channels"/f"{day}_patches.npz") as f:
            mask=f["mask"]
            original=((f["target"]==1)&mask).sum((1,2))
            x=np.stack([f["vh"],f["vv"]],axis=1)
        with np.load(data/HERE.name/f"{day}_targets.npz") as f:
            ds.append((x,mask,original,f["heat"],f["identity"]))
    counts=[d[2] for d in ds]
    x=torch.from_numpy(np.concatenate([d[0] for d in ds])).cuda()
    mask=torch.from_numpy(np.concatenate([d[1] for d in ds])[:,None]).cuda()
    heat=torch.from_numpy(np.concatenate([d[3] for d in ds])[:,None]).cuda()
    ids=np.concatenate([d[4] for d in ds])
    del ds
    summary={}
    perm={}
    for seed in SEEDS:
        selected,signature=schedule(counts,seed)
        shuffled,perm[seed]=shuffle_labels(ids,selected,len(counts[0]),seed)
        counts_by_arm=[]
        for arm in ARMS:
            y=torch.from_numpy((shuffled if arm=="shuffled" else ids)[:,None]).cuda()
            net=make_model(data,seed).cuda().train()
            initial=fingerprint(net)
            if arm=="true":paired_initial=initial
            assert initial==paired_initial
            optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
            losses=[]
            presented=np.zeros(3,dtype=int)
            for ix in selected:
                o,s=net(x[ix])
                o=o[:,:,PAD:PAD+WIN,PAD:PAD+WIN]
                s=s[:,:,PAD:PAD+WIN,PAD:PAD+WIN]
                valid,target,cls=mask[ix],heat[ix],y[ix]
                pos=(target==1)&valid
                prob=o.sigmoid()
                pos_term=F.softplus(-o)*(1-prob).square()*pos
                neg_term=F.softplus(o)*prob.square()*(1-target)**4*valid
                local=(pos_term.sum()+neg_term.sum())/pos.sum().clamp_min(1)
                known=cls>=0
                ids_loss=(F.binary_cross_entropy_with_logits(s,cls.clamp_min(0).to(s.dtype),reduction="none")*known).sum()/known.sum().clamp_min(1)
                loss=local+ids_loss if arm!="center" else local
                optimizer.zero_grad();loss.backward();optimizer.step()
                presented+=np.array([int(pos.sum()),int((cls==1).sum()),int((cls==0).sum())])
                losses.append([float(local.detach()),float(ids_loss.detach())])
            counts_by_arm.append(presented.tolist())
            assert presented[1]==int(np.concatenate(counts)[selected].sum())
            assert sum(q["presented_nonship"] for q in perm[seed]["by_date"].values())==presented[2]
            key=f"{arm}_{seed}"
            torch.save(net.state_dict(),data/HERE.name/(key+".pt"))
            summary[key]=dict(initial_sha256=initial,schedule_sha256=signature,object_center_exposure=int(presented[0]),
                label_ship_exposure=int(presented[1]),label_nonship_exposure=int(presented[2]),
                identity_loss_applied=arm!="center",first8_mean_center_and_identity=np.mean(losses[:8],0).tolist(),
                last8_mean_center_and_identity=np.mean(losses[-8:],0).tolist(),parameters=sum(p.numel() for p in net.parameters()))
            print(key,counts_by_arm[-1],flush=True)
        assert counts_by_arm[0]==counts_by_arm[1]==counts_by_arm[2]
    put(HERE/"training.json",dict(steps=96,batch=4,seeds=SEEDS,device=torch.cuda.get_device_name(),fits=summary,
                                 identity_permutations=perm))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    train(p.parse_args().data)
