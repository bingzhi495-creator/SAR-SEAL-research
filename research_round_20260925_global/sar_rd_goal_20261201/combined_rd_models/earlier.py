"""Repeat the exact raw dual-polarization detector on the earlier acquisition, without any vessel labels."""
import argparse
from pathlib import Path
import sys
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT/"teacher_direct_rd"))
TRAIN="20200719"
WORK=OUT/"private"/TRAIN


def project():
    from mosaic import POLS,new_array,observations,focused_path,load,save
    target=WORK/"raw"
    target.mkdir(parents=True,exist_ok=True)
    meta=load(focused_path(TRAIN)/"image.json")
    shape=tuple(meta["shape"])
    support=new_array(WORK/"support.npy",shape,np.uint16)
    bands=[new_array(target/(p+"_dB.npy"),shape,np.float16) for p in POLS]
    count=0
    for n,block in observations(TRAIN,1):
        if block is None:
            continue
        count+=1
        y,x,margin,values=block
        keep=margin>support[y,x]
        y,x=y[keep],x[keep]
        support[y,x]=margin[keep]
        for a,b in zip(values,bands):
            b[y,x]=np.rint(20*np.log10(a[keep])).astype(np.float16)
    for m in [support,*bands]:
        m.flush()
    report=dict(day=TRAIN,registered_charts=364,charts_with_positive_dual_support=count,
        shape=list(shape),epsg=meta["epsg"],raw_formula="round(20*log10(projected amplitude))",
        focused_pixel_values_read=0,object_labels_read=0,
        supported_ground_grid_centres=int(sum(np.count_nonzero(support[y:y+128]) for y in range(0,shape[0],128))))
    save(OUT/"mosaic.json",report)
    save(OUT/"raw_mosaic.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("project","scan"))
    if parser.parse_args().stage=="project":
        project()
    else:
        from detect import run
        run("raw",stage=WORK,report_dir=OUT,day=TRAIN)
