"""Keep the original same-date, same-class gallery and stratify query centres by training distance."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / "raw_pair_retrieval"))
from compare import pixel_vectors, matches, Encoder, SEEDS, encode, windows


def main(data):
    torch.set_num_threads(2)
    geo = data / HERE.name
    t = Transformer.from_crs(4326,32631,always_xy=True)
    def load_positions(d):
        with np.load(geo / (d+".npz")) as f:
            return np.column_stack(t.transform(*f["lonlat"].T))
    src = np.concatenate([load_positions(d) for d in ("20200407","20200421","20200511","20200514","20200630")])
    assert src.shape==(377,2)
    tree = cKDTree(src)
    all_rows = {}
    for day in ("20200824","20200910"):
        arr = windows(day)
        distances = tree.query(load_positions(day))[0]
        scores = {}
        for block in (1,2,4):
            rd,foc = [pixel_vectors(arr[k],np.ones((32,32),dtype=bool), block,False)[0] for k in ("rd","focused")]
            scores[f"pixel_{block}"] = matches(rd @ foc.T,arr["y"])[1]
        for seed in SEEDS:
            model = Encoder()
            model.load_state_dict(torch.load(data/"paired_semantic_space"/f"paired_{seed}.pt",map_location="cpu",weights_only=True))
            model.eval()
            rd,foc = [encode(model,arr[k])[1] for k in ("rd","focused")]
            scores[f"paired_{seed}"] = matches(rd @ foc.T,arr["y"])[1]
        old=json.loads((HERE.parent / "paired_semantic_space/window_results.json").read_bytes())
        for seed in SEEDS:
            assert np.mean(scores[f"paired_{seed}"]) == old["seeds"][str(seed)]["paired"]["by_day"][day]["within_class"]["top1"]
        info = {}
        for name,mask in (("within_2100m",distances<=2100),("beyond_2100m",distances>2100)):
            y = arr["y"]
            chances = np.where(y==1,1/sum(y==1),1/sum(y==0))
            info[name] = dict(ships=int(sum((y==1)&mask)),nonships=int(sum((y==0)&mask)),chance=float(chances[mask].mean()),
                              top1={k:float(v[mask].mean()) for k,v in scores.items()})
        all_rows[day] = info
    (HERE/"retrieval_results.json").write_text(json.dumps(all_rows,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    main(p.parse_args().data)
