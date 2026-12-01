"""Replay already-trained July models without access to the later event tables."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"ossdd_dense_detector"))
from dense import CenterModel, SEEDS, peak_indices, suppress

ARMS=("source","position_rd","random_rd")
def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def run(day,data,hard=False):
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets={}
    runs={"source":(data/"ossdd_dense_detector","position")}
    runs.update({arm:(data/"ossdd_dense_adaptation",arm) for arm in ARMS[1:]})
    signals=("rd","focused")
    if hard:
        names=[a+"_"+w for a in ("position","random") for w in ("plain","hard","matched")]
        runs={name:(data/"dense_hard_background",name) for name in names}
        signals=("rd",)
    for arm,(folder,base) in runs.items():
        nets[arm]=[]
        for seed in SEEDS:
            net=CenterModel().to(device).eval()
            net.load_state_dict(torch.load(folder/f"{base}_{seed}.pt",map_location=device))
            nets[arm].append(net)
    cache=data/HERE.name/day
    grid=read(cache/"grid.json")
    candidates={arm+"__"+signal:[] for arm in runs for signal in signals}
    for name in grid["files"]:
        with np.load(cache/name,allow_pickle=False) as tile,torch.inference_mode():
            sr,sc,h,w=tile["core"]
            r0,c0=tile["offset"]
            mask=tile["domain"]
            for signal in signals:
                x=torch.from_numpy(tile[signal][None,None]).to(device)
                for arm,group in nets.items():
                    field=torch.stack([model(x) for model in group]).mean(0)[0,0].cpu().numpy()
                    r,c=peak_indices(field,mask)
                    keep=(r>=sr)&(r<sr+h)&(c>=sc)&(c<sc+w)
                    r,c=r[keep],c[keep]
                    candidates[arm+"__"+signal].append(np.column_stack((field[r,c],r+r0,c+c0)))
    output={}
    for k,shards in candidates.items():
        loc=np.concatenate(shards)
        all_peaks=[("sea",float(s),0,0,int(r),int(c),c*20.,r*20.) for s,r,c in loc]
        output[k]=np.array([(v[1],v[4],v[5]) for v in suppress(all_peaks)]).reshape(-1,3)
    if hard:
        with np.load(cache/"calls.npz",allow_pickle=False) as baseline:
            for init in ("position","random"):
                assert np.array_equal(output[init+"_plain__rd"],baseline[init+"_rd__rd"])
    np.savez_compressed(cache/("calls_hard.npz" if hard else "calls.npz"),**output)
    print(day,{k:len(v) for k,v in output.items()})

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("day",choices=("20200824","20200910"))
    p.add_argument("data",type=Path)
    p.add_argument("--hard",action="store_true")
    args=p.parse_args()
    run(args.day,args.data,args.hard)

