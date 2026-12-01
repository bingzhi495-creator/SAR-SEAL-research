"""Compare the training-locked phase projection with its true and mismatched validation SLC."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import tifffile
from phase_projection import agreement


def main(a):
    groups=defaultdict(list)
    for f in sorted(a.projection.glob("*.npy")):
        xml=ET.parse(a.metadata/("DB_OPENSAR_VD_"+f.stem+".xml"))
        groups[xml.findtext("SARData/SARProduct"),xml.findtext("SARData/SLCSwath")].append(f)
    if sum(map(len,groups.values()))!=311 or len({k[0] for k in groups})!=2:
        raise ValueError("Incomplete independent validation pairs")
    rng=np.random.default_rng(43)
    stats=defaultdict(list)
    for (scene,_),files in sorted(groups.items()):
        n=len(files)
        if n<2:
            continue
        order=rng.permutation(n)
        shuffle=np.empty(n,dtype=int)
        shuffle[order]=np.roll(order,1)
        for i,f in enumerate(files):
            projected=np.load(f,allow_pickle=False)
            def slc(k):
                return np.abs(tifffile.imread(a.slc/("DB_OPENSAR_VD_"+files[k].stem+"_SLC_VH.tiff")))
            true,control=agreement(projected,slc(i)),agreement(projected,slc(shuffle[i]))
            if true is not None and control is not None:
                for key in (scene,"all"):
                    stats[key].append((true,control))
    out={}
    for name,pairs in stats.items():
        values=np.array(pairs)
        out[name]=dict(n=len(pairs),true_median=float(np.median(values[:,0])),
                       shuffled_median=float(np.median(values[:,1])),
                       true_greater=int((values[:,0]>values[:,1]).sum()))
    a.out.write_text(json.dumps(dict(split="validation",pairs=out,seed=43),indent=2)+"\n",encoding="utf-8")
    print(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("projection","metadata","slc","out"):
        p.add_argument("--"+name,required=True,type=Path)
    main(p.parse_args())
