"""Independently recompute two-head logits in float64 and test their ranking before and after multiplication."""
from pathlib import Path
import argparse
import os
import sys

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score,roc_auc_score
import torch
from fit_hierarchy import HERE,MODES,SEEDS,network
import json


def ranks(y,p):
    subsets={"ship_vs_nonship":y!=2,"ship_vs_sea":y!=0}
    return {k:dict(auc=float(roc_auc_score(y[sel]==1,p[sel])),ap=float(average_precision_score(y[sel]==1,p[sel])))
            for k,sel in subsets.items()}

def calculate(x,params):
    kernel=params["0.weight"][:,0]
    hidden=np.maximum(np.einsum("ijk,njk->ni",kernel,x)+params["0.bias"],0)
    return expit(hidden@params["3.weight"].T+params["3.bias"])


def main(project,data):
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project);os.environ["SAR_RD_DATA_ROOT"]=str(data)
    sys.path.insert(0,str(HERE.parent/"coarse_sea_training"))
    from train import features
    _,(hx,y,days)=features()
    results=json.loads((HERE/"source.json").read_bytes())["results"]
    torch.set_num_threads(2)
    late=days=="20200620"
    out={}
    for m in MODES:
        all_probs=[];errors=[]
        for s in SEEDS:
            state=torch.load(data/HERE.name/f"{m}_{s}.pt",map_location="cpu",weights_only=True)
            net=network().eval();net.load_state_dict(state)
            computed=calculate(hx.astype(float),{k:v.numpy().astype(float) for k,v in state.items()})
            with torch.no_grad():original=net(torch.from_numpy(hx[:,None])).sigmoid().numpy()
            errors.append(float(np.max(abs(computed-original))))
            assert errors[-1]<2e-6
            all_probs.append(computed)
        all_probs=np.stack(all_probs);reads={"object_head":all_probs[:,:,0].mean(axis=0),
          "conditional_ship_head":all_probs[:,:,1].mean(axis=0),"product":all_probs.prod(axis=2).mean(axis=0)}
        checks={k:{"all_held_source_days":ranks(y,v),"june20_only":ranks(y[late],v[late])} for k,v in reads.items()}
        for typ,label in (("known_objects","ship_vs_nonship"),("ship_vs_weak","ship_vs_sea")):
            for metric in ("auc","ap"):
                assert abs(checks["product"]["all_held_source_days"][label][metric]-results[m][typ][metric])<1e-6
        # Exactly on the recorded float32 decision boundary a float64 implementation may differ
        # by a few ulps. Separate those positions from clear decision disagreements.
        t=results[m]["threshold"];p=reads["product"]
        sel=p[late]>=t
        official=results[m]["final_source_date"]["selected"]
        for tag,cls in (("ships",1),("explicit_nonships",0),("weak_background",2)):
            assert int(np.count_nonzero(sel&(y[late]==cls)))==official[tag]
        out[m]=dict(maximum_abs_head_error=max(errors),held_source_crops=len(y),output=checks)
    (HERE/"head_verification.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();main(a.project,a.data)
