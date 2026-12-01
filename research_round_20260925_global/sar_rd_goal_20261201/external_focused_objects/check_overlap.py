"""Aggregate cross-date geographical reuse without passing locations into a classifier."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

from train_objects import DATES, HERE, ROOT, assemble, metric
sys.path.insert(0,str(ROOT/"gfw_few_shot"))
from geography import references_for_saved_rows, held, xyz


def run(cache):
    fit = assemble(cache)["train"]
    lonlat = fit[-1]
    tree = cKDTree(xyz(lonlat[:,1],lonlat[:,0]))
    source = json.loads((HERE/"results.json").read_text())["mean_scores"]
    masks,labels = {},{}
    for day in DATES:
        with np.load(ROOT/"gfw_candidate_transfer/private"/(day+".npz"),allow_pickle=False) as data:
            truth,tiles = held(day)
            points = references_for_saved_rows(day,truth,tiles,data)
            masks[day] = tree.query(points)[0] <=200
            labels[day] = data["y"]
    output = {}
    for tag,days in [(d,(d,)) for d in DATES]+[("later_three",DATES[1:])]:
        mask = np.concatenate([masks[d] for d in days])
        y = np.concatenate([labels[d] for d in days])
        sub = {}
        for name,m in (("within_200m",mask),("outside_200m",~mask)):
            block = {"ships":int(y[m].sum()),"nonships":int(m.sum()-y[m].sum())}
            for mode in source:
                with np.load(cache/("scores_"+mode+".npz"),allow_pickle=False) as scores:
                    v = np.concatenate([scores[d+"_rd"] for d in days])
                block[mode] = metric(y[m],v[m],source[mode]["source"]["threshold"]) if m.any() else None
            sub[name] = block
        output[tag] = sub
    (HERE/"geography.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path,default=HERE/"private")
    run(parser.parse_args().cache)
