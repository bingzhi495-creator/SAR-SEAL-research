"""Check two frozen whole-scene outputs against the upstream inference routine on a fixed interior tile."""
import ast
import argparse
import json
from pathlib import Path
import sys
import types

import numpy as np
import tifffile
import torch

from scan import HERE,BASE,load_net


def main(work,output):
    torch.set_num_threads(2)
    net=load_net(BASE)
    source=BASE/"model/training/val_dataset.py"
    node,=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=="normalize_band"]
    val=types.ModuleType("training.val_dataset")
    val.np=np
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),"exec"),val.__dict__)
    sys.modules["training.val_dataset"]=val
    from inference import run_inference as upstream
    loader=upstream.DataLoader
    def serial_loader(*args,**kwargs):
        kwargs["num_workers"]=0
        return loader(*args,**kwargs)
    upstream.DataLoader=serial_loader
    scene=work/"inference_reference/fixed"
    scene.mkdir(parents=True,exist_ok=True)
    stride=3584-704
    y,x=2*stride,3*stride
    for pol in ("VV","VH"):
        mat=np.load(work/(pol+"_dB.npy"),mmap_mode="r")
        tifffile.imwrite(scene/(pol+"_dB.tif"),mat[y:y+3584,x:x+3584],photometric="minisblack")
    result=upstream.predict_scene_and_return_mm([net],str(scene.parent),scene.name,use_fp16=True,rotate=True)
    # Only compare pixels of the fixed tile that receive exactly the same context in both scans.
    low,high=352,2880
    report={}
    for key,name in (("center_mask","center"),("vessel_mask","vessel")):
        expected=result[key][low:high,low:high]
        observed=np.load(work/(name+".npy"),mmap_mode="r")[y+low:y+high,x+low:x+high]
        diff=int(np.max(np.abs(observed.astype(np.int16)-expected.astype(np.int16))))
        if diff:raise ValueError("Mismatch against upstream inference at mutually retained pixels")
        report[name]=dict(compared_pixels=expected.size,max_uint8_difference=diff,
                          nonzero_reference_pixels=int(np.count_nonzero(expected)))
    output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--work",type=Path,default=BASE/"production")
    p.add_argument("--output",type=Path,default=HERE/"inference_parity.json")
    args=p.parse_args()
    main(args.work,args.output)
