"""Stream projected RD input to the matching frozen CUDA runtime over process pipes."""
from contextlib import contextmanager
import argparse
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
HEADER = struct.Struct("<II")


def detector(data, project, device):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path.insert(0,str(HERE.parent/"dense_polar_channels"))
    import torch
    import train_scan as base

    if device=="cuda":
        base.adapt.gpu_setup()
    else:
        torch.set_num_threads(4)
    models=[]
    for seed in base.SEEDS:
        _,model=base.model(data,seed,torch)
        model.load_state_dict(torch.load(data/"dense_polar_channels"/f"aligned_{seed}.pt",
                                        map_location="cpu",weights_only=True))
        models.append(model.to(device).eval())

    def evaluate(fields):
        with torch.inference_mode():
            x=torch.from_numpy(fields[None]).to(device)
            return torch.stack([m(x) for m in models]).mean(0)[0,0].cpu().numpy()
    return evaluate


def serve(data,project):
    evaluate=detector(data,project,"cuda")
    src,dest=sys.stdin.buffer,sys.stdout.buffer
    dest.write(b"READY")
    dest.flush()
    while True:
        header=src.read(HEADER.size)
        if not header:
            return
        h,w=HEADER.unpack(header)
        content=src.read(2*h*w*4)
        fields=np.frombuffer(content,dtype="<f4").copy().reshape(2,h,w)
        dest.write(evaluate(fields).astype("<f4",copy=False).tobytes())
        dest.flush()


@contextmanager
def backend(data,project,gpu_python):
    if not gpu_python:
        yield detector(data,project,"cpu")
        return
    profile=dict(os.environ)
    profile.pop("PYTHONPATH",None)
    child=subprocess.Popen([str(gpu_python),"-B",str(Path(__file__).resolve()),str(data),str(project)],
                           stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=profile,
                           creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    try:
        if child.stdout.read(5)!=b"READY":
            raise RuntimeError("Frozen CUDA worker failed to start")

        def evaluate(fields):
            _,h,w=fields.shape
            child.stdin.write(HEADER.pack(h,w))
            child.stdin.write(fields.astype("<f4",copy=False).tobytes())
            child.stdin.flush()
            result=child.stdout.read(h*w*4)
            if len(result)!=h*w*4:
                raise RuntimeError("Frozen CUDA worker returned an incomplete tile")
            return np.frombuffer(result,dtype="<f4").reshape(h,w)

        yield evaluate
    finally:
        child.stdin.close()
        child.stdout.close()
        if child.wait()!=0:
            raise RuntimeError("Frozen CUDA worker returned an error")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("project",type=Path)
    args=parser.parse_args()
    serve(args.data,args.project)
