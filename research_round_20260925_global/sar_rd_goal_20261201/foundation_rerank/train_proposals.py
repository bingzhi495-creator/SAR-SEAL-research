"""Infer blind boxes for the fixed 240 training projections with the existing VH detector."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"sar_rd_cv_training_20261201"))
from train_cv import build_model


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("vh","teacher","out"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    files=sorted(a.vh.glob("*.npy"))
    if len(files)!=240:
        raise ValueError("Expected the preselected 240 training charts")
    model,_,_=build_model(SimpleNamespace(model="faster",min_size=448,max_size=640))
    model.load_state_dict(torch.load(a.teacher,weights_only=True,map_location="cpu"))
    model.eval().cuda()
    output={}
    with torch.inference_mode():
        for start in range(0,len(files),3):
            batch=files[start:start+3];images=[]
            for f in batch:
                x=np.abs(np.load(f,allow_pickle=False)).astype("float32")
                tensor=torch.from_numpy(np.clip(x/max(np.percentile(x,99.8),1.e-6),0,1))
                images.append(tensor.cuda()[None].repeat(3,1,1))
            for f,pred in zip(batch,model(images)):
                output[f.stem]={"boxes":pred["boxes"].cpu().tolist(),"scores":pred["scores"].cpu().tolist()}
    a.out.write_text(json.dumps(output),encoding="utf8")
