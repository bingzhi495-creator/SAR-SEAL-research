"""Evaluate measured, separately normalized VV and VH with the same full frozen backbones."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"native_rd_large_sar"))
from features import ROOT, SHA256, SIZE, SEEDS, make_model, signature, put


def run(data, device):
    checkpoint=ROOT/"foundation_rerank/private/s1_moco.pth"
    assert checkpoint.stat().st_size==SIZE and hashlib.sha256(checkpoint.read_bytes()).hexdigest()==SHA256
    cache=data/HERE.name
    torch.set_num_threads(3)
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with np.load(cache/"inputs.npz") as z:
        images={k:(torch.from_numpy(z[k])+1.)*.5 for k in ("focused","rd")}
    backbones={}
    for arm in ("moco",*(f"random_{s}" for s in SEEDS)):
        net=make_model(arm,checkpoint,device)
        sig=signature(net)
        outputs={}
        domain_info={}
        for domain,t in images.items():
            assert t.shape[1:]==(2,64,64) and torch.isfinite(t).all() and t.min()>=0 and t.max()<=1
            assert not torch.any((t[:,0]==t[:,1]).flatten(1).all(1))
            with torch.inference_mode():
                feature=np.concatenate([net(a.to(device)).cpu().numpy() for a in t.split(32)])
            assert feature.shape==(len(t),2048) and np.isfinite(feature).all()
            outputs[domain]=feature
            domain_info[domain]=dict(items=len(t),feature_dimensions=feature.shape[1],
                vv_range=[float(t[:,0].min()),float(t[:,0].max())],
                vh_range=[float(t[:,1].min()),float(t[:,1].max())])
        assert sig==signature(net) and not any(p.requires_grad for p in net.parameters())
        backbones[arm]=dict(frozen_state_sha256=sig,inputs=domain_info,parameters=sum(p.numel() for p in net.parameters()))
        np.savez_compressed(cache/(arm+".npz"),**outputs)
        print(arm,flush=True)
    put(HERE/"backbones.json",dict(checkpoint_sha256=SHA256,checked_bytes=SIZE,
        input_order=["VV","VH"],views_are_individual_relative_power=True,backbones=backbones))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    a=p.parse_args()
    run(a.data,a.device)

