"""Development reference: full focused-SLC inference with the fixed SSDD teacher."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import tifffile
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"sar_rd_cv_training_20261201"))
from train_cv import build_model


def main(args):
    args.model="faster"
    args.min_size=448
    args.max_size=640
    net, _, _ = build_model(args)
    net.load_state_dict(torch.load(args.teacher, map_location="cpu", weights_only=True))
    net=net.eval().to("cuda")
    if args.projection:
        files=sorted(args.projection.glob("*.npy"))
    else:
        files=sorted((args.focused/"val").glob("*_SLC_VH.tiff"))
    if getattr(args,"projection_roster",None):
        ids=json.loads(args.projection_roster.read_text(encoding="utf8"))["chart_ids"]
        if not args.projection or not ids or len(ids)!=len(set(ids)) or {f.stem for f in files}!=set(ids):
            raise ValueError("Projection files differ from the complete registered development roster")
    elif len(files)!=311:
        raise ValueError("Need all 311 public validation SLC images.")
    predictions={}
    with torch.inference_mode():
        for i in range(0,len(files),4):
            inputs=[]
            for f in files[i:i+4]:
                z=np.load(f,allow_pickle=False) if args.projection else tifffile.imread(f)
                a=np.abs(z).astype("float32")
                if not np.isfinite(a).all() or a.shape!=(512,512):
                    raise ValueError(f.name)
                # Linear amplitude with a fixed per-chip percentile stretch.
                hi=max(float(np.percentile(a,99.8)),1e-6)
                x=torch.from_numpy(np.clip(a/hi,0,1)).to("cuda")
                inputs.append(x[None].repeat(3,1,1))
            for f,p in zip(files[i:i+4],net(inputs)):
                idx=f.stem if args.projection else f.stem.split("_")[3]
                predictions[idx]={"boxes":p["boxes"].cpu().tolist(),"scores":p["scores"].cpu().tolist()}
    args.out.write_text(json.dumps(predictions),encoding="utf-8")
    print(len(predictions),sum(len(v["scores"]) for v in predictions.values()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("teacher","out"): p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--projection-roster",type=Path)
    inputs=p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--focused",type=Path)
    inputs.add_argument("--projection",type=Path)
    main(p.parse_args())
