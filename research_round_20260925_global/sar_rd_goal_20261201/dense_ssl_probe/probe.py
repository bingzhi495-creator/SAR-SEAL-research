"""Freeze verified two-band Sentinel-1 filters or an identical random encoder, and train a dense head."""
from pathlib import Path
from collections import defaultdict
import argparse
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50
from inputs import ARMS, CONTEXT, WINDOW, EARLY, LATER, SEEDS, HERE, ROOT, POLAR, adapt, get, put, schedule, split
from dense import peak_indices, suppress

DIGEST = "906e4356da0ff06ce0388cba50dd4f310ba6abbee706c5303c129d8aead98082"


def state_digest(module):
    h = hashlib.sha256()
    for key,tensor in module.state_dict().items():
        h.update(key.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Probe(nn.Module):
    def __init__(self, seed, weights=None):
        super().__init__()
        torch.manual_seed(seed)
        model = resnet50(weights=None)
        model.conv1 = nn.Conv2d(2,64,7,stride=2,padding=3,bias=False)
        nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
        model.fc = nn.Identity()
        if weights is not None:
            model.load_state_dict(weights, strict=True)
        self.backbone = nn.Sequential(model.conv1,model.bn1,model.relu,model.maxpool,model.layer1[0])
        self.backbone.requires_grad_(False).eval()
        torch.manual_seed(seed+1000)
        self.head = nn.Sequential(nn.Conv2d(256,16,1),nn.ReLU(),nn.Conv2d(16,1,1))
        nn.init.constant_(self.head[-1].bias,-3)
        self.register_buffer("feature_mean",torch.zeros(1,256,1,1))
        self.register_buffer("feature_sd",torch.ones(1,256,1,1))

    def features(self,x):
        return self.backbone(((x+2)*.25).clamp(0,1))

    def heat(self,features,height,width):
        z = ((features-self.feature_mean)/self.feature_sd).clamp(-5,5)
        low = self.head(z)
        h,w = low.shape[-2:]
        # Native stride-four feature cell (i,j) lies at the original pixel (4i,4j).
        with_edge = F.pad(low,(0,1,0,1),mode="replicate")
        return F.interpolate(with_edge,(4*h+1,4*w+1),mode="bilinear",align_corners=True)[:,:,:height,:width]

    def dense(self,x,row,col):
        top,left = int(row)%4,int(col)%4
        height,width = x.shape[-2:]
        x = F.pad(x,(left,0,top,0))
        full = self.heat(self.features(x),x.shape[-2],x.shape[-1])
        return full[:,:,top:top+height,left:left+width]


def train(data,checkpoint):
    adapt.gpu_setup()
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != DIGEST:
        raise ValueError("Public checkpoint SHA-256 mismatch")
    weights = torch.load(checkpoint,map_location="cpu",weights_only=True)
    cache = data/HERE.name
    inputs = [np.load(cache/f"{day}_images.npy",mmap_mode="r") for day in EARLY]
    tables = []
    for day in EARLY:
        with np.load(data/"dense_polar_channels"/f"{day}_patches.npz") as f:
            tables.append((f["target"],f["mask"]))
    counts = [((t==1)&m).sum((1,2)) for t,m in tables]
    targets = torch.from_numpy(np.concatenate([t for t,_ in tables])[:,None]).cuda()
    masks = torch.from_numpy(np.concatenate([m for _,m in tables])[:,None]).cuda()
    result = {}
    for seed in SEEDS:
        selected,signature = schedule(counts,seed)
        unique,inv = np.unique(selected,return_inverse=True)
        lookup = inv.reshape(selected.shape)
        raw = np.stack([inputs[0][i] if i<len(inputs[0]) else inputs[1][i-len(inputs[0])] for i in unique])
        images = torch.from_numpy(raw).cuda()
        for arm in ARMS:
            net = Probe(seed, weights if arm=="moco" else None).cuda()
            initial_head = state_digest(net.head)
            initial_backbone = state_digest(net.backbone)
            if arm=="random":
                assert initial_head == result[f"moco_{seed}"]["initial_head_sha256"]
            with torch.no_grad():
                features = torch.cat([net.features(batch) for batch in images.split(8)])
                # Estimate moments only on the actual, unique, exposed early training centres.
                total = torch.zeros(256,dtype=torch.float64,device="cuda")
                sqtotal = total.clone()
                cells = 0
                for k,chunk in enumerate(features.split(8)):
                    ids = unique[k*8:k*8+len(chunk)]
                    valid = masks[ids,0,::4,::4]
                    crop = chunk[:,:,CONTEXT//4:(CONTEXT+WINDOW)//4,CONTEXT//4:(CONTEXT+WINDOW)//4]
                    samples = crop.permute(0,2,3,1)[valid].double()
                    total += samples.sum(0)
                    sqtotal += samples.square().sum(0)
                    cells += len(samples)
                mean = total/cells
                sd = (sqtotal/cells-mean.square()).clamp_min(0).sqrt()
                net.feature_mean.copy_(mean.float().view(1,-1,1,1))
                net.feature_sd.copy_(sd.clamp_min(.001).float().view(1,-1,1,1))
            opt = torch.optim.AdamW(net.head.parameters(),lr=.001,weight_decay=.001)
            losses = []
            for step,ix in enumerate(selected):
                heat,mask = targets[ix],masks[ix]
                logits = net.heat(features[lookup[step]],WINDOW+2*CONTEXT,WINDOW+2*CONTEXT)
                logits = logits[:,:,CONTEXT:CONTEXT+WINDOW,CONTEXT:CONTEXT+WINDOW]
                positive = (heat==1)&mask
                p = logits.sigmoid()
                neg = F.softplus(logits)*p.square()*(1-heat)**4*mask
                pos = F.softplus(-logits)*(1-p).square()*positive
                loss = (neg.sum()+pos.sum())/positive.sum().clamp_min(1)
                opt.zero_grad();loss.backward();opt.step()
                losses.append(float(loss.detach()))
            assert state_digest(net.backbone)==initial_backbone
            name=f"{arm}_{seed}"
            result[name]=dict(frozen_sha256=initial_backbone,frozen_unchanged=True,initial_head_sha256=initial_head,
                schedule_sha256=signature,unique_windows=len(unique),early_feature_cells=cells,clamped_sd_channels=int((sd<.001).sum()),
                center_exposures=int(np.concatenate(counts)[selected].sum()),first8_mean_loss=float(np.mean(losses[:8])),
                last8_mean_loss=float(np.mean(losses[-8:])),frozen_parameters=sum(p.numel() for p in net.backbone.parameters()),
                trainable_parameters=sum(p.numel() for p in net.head.parameters()))
            torch.save(net.state_dict(),cache/f"{name}.pt")
            print(name,result[name],flush=True)
            del features,net
    put(HERE/"training.json",dict(source_sha256=digest,steps=96,batch=4,device=torch.cuda.get_device_name(),fits=result))


def predict(data,day):
    adapt.gpu_setup()
    src = data/"dense_polar_channels"/day
    local = data/HERE.name
    models = {}
    for arm in ARMS:
        models[arm] = []
        for seed in SEEDS:
            m = Probe(seed)
            m.load_state_dict(torch.load(local/f"{arm}_{seed}.pt",map_location="cpu",weights_only=True))
            models[arm].append(m.cuda().eval())
    rows = defaultdict(list)
    checks = {}
    cells = 0
    for name in get(src/"grid.json")["files"]:
        with np.load(src/name) as z, torch.inference_mode():
            r0,c0 = z["offset"]
            sr,sc,h,w = z["core"]
            r,c = r0+sr,c0+sc
            if day in EARLY and split(day,r,c)!="cal":
                continue
            domain = z["domain"]
            mask = np.zeros_like(domain)
            rr,cc = np.ogrid[r:r+h,c:c+w]
            mask[sr:sr+h,sc:sc+w]=domain[sr:sr+h,sc:sc+w] & (adapt.inside(rr,cc) if day in EARLY else True)
            cells += int(mask.sum())
            image = torch.from_numpy(np.stack((z["vv"],z["vh"]))[None]).cuda()
            for arm,nets in models.items():
                fields = {}
                for seed,net in zip(SEEDS,nets):
                    field=net.dense(image,r0,c0)
                    key=f"{arm}_{seed}"
                    if key not in checks and min(image.shape[-2:])>=147:
                        # Offset deliberately breaks stride alignment on both axes.
                        a,b=11,13
                        subset=net.dense(image[:,:,a:a+129,b:b+129],r0+a,c0+b)
                        sl=slice(CONTEXT,-CONTEXT)
                        diff=(subset[:,:,sl,sl]-field[:,:,a+CONTEXT:a+129-CONTEXT,b+CONTEXT:b+129-CONTEXT]).abs().max().item()
                        assert diff<.0002, diff
                        checks[key]=diff
                    fields[key]=field
                fields[arm]=torch.stack(list(fields.values())).mean(0)
                for key,tensor in fields.items():
                    f=tensor[0,0].cpu().numpy()
                    a,b=peak_indices(f,domain)
                    keep=mask[a,b]
                    a,b=a[keep],b[keep]
                    rows[key].append(np.column_stack((f[a,b],r0+a,c0+b)))
    calls={}
    for key,records in rows.items():
        raw=[("sea",float(s),0,0,int(r),int(c),c*20.,r*20.) for s,r,c in np.concatenate(records)]
        calls[key]=np.asarray([(p[1],p[4],p[5]) for p in suppress(raw)]).reshape(-1,3)
    expected=get(POLAR/"admission.json")[day]["cal_cells"] if day in EARLY else get(src/"grid.json")["joint_core_cells"]
    assert cells==expected and len(checks)==4
    np.savez_compressed(local/f"{day}_calls.npz",**calls)
    put(HERE/f"scan_{day}.json",dict(cells=cells,area_km2=cells*.0004,origin_aligned_crop_max_abs_logit_error=checks,
                                    proposals_after_240m_suppression={k:len(v) for k,v in calls.items()}))
    print(day,cells,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("train","predict"))
    p.add_argument("data",type=Path)
    p.add_argument("--checkpoint",type=Path,default=ROOT/"foundation_rerank/private/s1_moco.pth")
    p.add_argument("--day",choices=(*EARLY,*LATER),default=EARLY[0])
    a=p.parse_args()
    train(a.data,a.checkpoint) if a.stage=="train" else predict(a.data,a.day)
