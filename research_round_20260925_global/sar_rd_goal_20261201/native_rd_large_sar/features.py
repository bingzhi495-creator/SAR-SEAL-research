"""Extract full frozen two-band ResNet50 embeddings with measured VH and a constant unavailable VV band."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet50

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT",HERE.parent))
sys.path.insert(0,str(ROOT/"foundation_rerank"))
from fetch_weights import SHA256,SIZE
SEEDS=(23,47,89)

def put(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")

def make_model(arm,checkpoint,device):
    seed=23 if arm=="moco" else int(arm.split("_")[-1])
    torch.manual_seed(seed)
    net=resnet50(weights=None)
    net.conv1=nn.Conv2d(2,64,7,stride=2,padding=3,bias=False)
    nn.init.kaiming_normal_(net.conv1.weight,mode="fan_out",nonlinearity="relu")
    net.fc=nn.Identity()
    if arm=="moco":
        net.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True),strict=True)
    return net.eval().requires_grad_(False).to(device)

def signature(net):
    h=hashlib.sha256()
    for k,v in net.state_dict().items():
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def prepare_input(x):
    assert x.ndim==3 and x.shape[1:]==(64,64) and x.dtype==np.float32 and np.isfinite(x).all() and abs(x).max()<=1
    vh=(torch.from_numpy(x)+1.)*.5
    return torch.stack((torch.full_like(vh,.5),vh),dim=1)

def main(data,checkpoint,device):
    assert checkpoint.stat().st_size==SIZE and hashlib.sha256(checkpoint.read_bytes()).hexdigest()==SHA256
    torch.set_num_threads(3)
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    cache=data/HERE.name;cache.mkdir(parents=True,exist_ok=True)
    with np.load(data/"native_rd_focus_transfer/paired.npz") as f:
        x={k:prepare_input(f[k]) for k in ("focused","rd")}
        assert len(x["focused"])==len(x["rd"])==531
    reports={}
    for arm in ("moco",*(f"random_{s}" for s in SEEDS)):
        model=make_model(arm,checkpoint,device)
        sig=signature(model)
        outputs={};info={}
        for domain,images in x.items():
            values=[];shape_check=[]
            def record(module,inp,out):shape_check.append(tuple(out.shape[1:]))
            handle=model.layer4.register_forward_hook(record)
            with torch.inference_mode():
                for batch in images.split(32):values.append(model(batch.to(device)).cpu().numpy())
            handle.remove()
            z=np.concatenate(values)
            assert all(s==(2048,2,2) for s in shape_check) and z.shape==(531,2048) and np.isfinite(z).all()
            outputs[domain]=z
            info[domain]=dict(items=len(z),last_feature_shape=list(shape_check[0]),output_dimensions=z.shape[1],
                              real_vh_range=[float(images[:,1].min()),float(images[:,1].max())],
                              all_vv_constant=bool(torch.all(images[:,0]==.5)))
        assert signature(model)==sig and not any(v.requires_grad for v in model.parameters())
        np.savez_compressed(cache/(arm+".npz"),**outputs)
        reports[arm]=dict(domains=info,parameters=sum(v.numel() for v in model.parameters()),
                          frozen_state_sha256=sig,eval_and_no_weight_updates=True)
        print(arm,flush=True)
    put(HERE/"backbones.json",dict(checkpoint_sha256=SHA256,checkpoint_size_bytes=SIZE,
        features=reports,device=str(device),pretrained_copies=1,random_seeds=SEEDS))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    p.add_argument("--checkpoint",type=Path,default=ROOT/"foundation_rerank/private/s1_moco.pth")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    a=p.parse_args();main(a.data,a.checkpoint,a.device)

