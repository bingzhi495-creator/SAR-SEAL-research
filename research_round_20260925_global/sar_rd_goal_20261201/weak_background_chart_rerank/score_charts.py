"""Apply fixed, matched focused-SAR source models to all previously verified native RD charts."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"native_rd_chart_rerank"))
from chart_scores import DAYS,folder,write
sys.path.insert(0,str(HERE.parent/"native_rd_crop_classification"))
from fit import Net,SEEDS
from prepare import rd_view

SOURCE=("original","empty","repeated_nonship")


def main(project,data,cache):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    cache.mkdir(exist_ok=True,parents=True)
    nets={}
    for source in SOURCE:
        for seed in SEEDS:
            net=Net()
            net.load_state_dict(torch.load(data/"native_rd_empty_training"/f"{source}_{seed}.pt",
                                           weights_only=True,map_location="cpu"))
            nets[source,seed]=net.eval()
    summary={}
    for day in DAYS:
        with np.load(data/"native_rd_chart_rerank/derived"/f"{day}_verified_chart.npz",allow_pickle=False) as z:
            ids=z["ids"];valid=z["valid"];sw=z["swath"];old=z["seed_probability"]
        paths={int(p.name.split("-VD_")[1].split("_")[0]):p for p in
               (folder(project,day)/"native").glob("*-vh-*-VD_*_rescaled.npy")}
        assert set(ids)==set(paths)
        rows=[]
        for k in ids[valid]:
            a=rd_view(np.load(paths[k],mmap_mode="r",allow_pickle=False))
            assert a is not None
            rows.append(a[0])
        tensor=torch.from_numpy(np.stack(rows)[:,None])
        arrays={}
        for source in SOURCE:
            score=np.full((len(ids),3),np.nan)
            for j,seed in enumerate(SEEDS):
                with torch.inference_mode():
                    score[valid,j]=torch.cat([nets[source,seed](x).sigmoid() for x in tensor.split(64)]).numpy()
            arrays[source]=score
        diff=float(np.max(np.abs(old[valid]-arrays["original"][valid])))
        assert diff==0.
        np.savez(cache/f"{day}_chart_scores.npz",id=ids,swath=sw,valid=valid,**arrays)
        summary[day]=dict(published=len(ids),emitted_charts=int(valid.sum()),old_max_abs_difference=diff)
        print(day,int(valid.sum()),flush=True)
    write(HERE/"admission.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ["project","data","cache"]:p.add_argument("--"+n,type=Path,required=True)
    main(**vars(p.parse_args()))
