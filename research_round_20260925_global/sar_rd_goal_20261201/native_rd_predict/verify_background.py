"""Replay both public research entry points against the archived development cohorts."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.fft import fft, fftshift
import torch

from predict_background import HERE, MODELS, load_background, prediction, scores
from prepare import native_locations


def run(data,study):
    torch.set_num_threads(2)
    days=("20200724","20200824","20200910")
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as s,np.load(data/"native_rd_multiref_transfer/cohort.npz") as m,np.load(data/"native_rd_empty_chips/empty.npz") as e:
        late=np.isin(s["day"],days)
        water=(e["sea"]=="all_sea_both")&e["represented"]
        x=np.concatenate((s["x"][late],m["x"],e["view"][water]))
        key=np.r_[s["key"][late],m["key"],e["key"][water]]
        day=np.r_[s["day"][late],m["day"],e["day"][water]]
        group=np.repeat((0,1,2),(late.sum(),len(m["key"]),water.sum()))
    assert len(x)==len(set(key))==461
    sources=native_locations(study,data)
    out={}
    for model,(folder,name) in MODELS.items():
        weights=data/folder
        models,t=load_background(weights,model)
        model_scores=scores(models,x)
        with np.load(weights/"held_scores.npz") as h:
            saved=h[name]
            diff=float(np.max(abs(model_scores-saved)))
            assert diff<2e-5 and np.array_equal(saved>=t,model_scores>=t)
        checked=0
        for d in days:
            for g in range(3):
                ix=next(i for i in np.flatnonzero((day==d)&(group==g)) if str(key[i]) in sources)
                path=sources[str(key[ix])]
                raw=np.load(path,allow_pickle=False)
                a=prediction(models,t,raw,"rc-complex")
                rd=np.abs(fftshift(fft(raw.astype("c16"),axis=0,norm="ortho"),axes=0))**2
                assert a==prediction(models,t,rd,"rd-power") and abs(a["ship_score"]-saved[ix])<2e-5
                if checked==0:
                    line=subprocess.run([sys.executable,str(HERE/"predict_background.py"),str(path),"--kind","rc-complex",
                        "--weights",str(weights),"--model",model],check=True,capture_output=True,text=True)
                    result=json.loads(line.stdout)
                    assert result==dict(model=model,**a)
                checked+=1
        out[model]=dict(all_461_scores_max_abs_error=diff,identical_calls_at_frozen_cut=True,
            raw_cases_both_input_forms=checked,public_cli_tested=True)
    (HERE/"background_verification.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("study",type=Path)
    args=p.parse_args();run(args.data,args.study)
