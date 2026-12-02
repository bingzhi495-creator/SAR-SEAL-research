"""Construct temporally fixed multiview CPHD power averages, preserving original-gate arrays."""
import argparse
from datetime import datetime,timedelta
from pathlib import Path
import json

import numpy as np

from plane import PublicFile,metadata,read_window,calculate,transfer
from water import CHANNELS


def main(url,cache,out):
    with np.load(cache/"plane_cache.npz",allow_pickle=False) as f:
        original={k:f[k] for k in f.files}
    with np.load(cache/"water_domain.npz",allow_pickle=False) as f:
        water=f["scoreable"]
    active=original["active"]
    footprint=active & np.isfinite(original["focused"]) & (original["focused"]>0)
    xyz=original["xyz"][footprint]
    sources=PublicFile(url)
    measured=[]
    try:
        meta=metadata(sources)
        epoch=datetime.fromisoformat(meta[1].findtext("Global/Timeline/CollectionStart").replace("Z","+00:00"))
        for fraction in (.25,.375,.5,.625,.75):
            x,p,v=read_window(sources,meta,fraction)
            rd=calculate(meta[3],x,p)
            focused=transfer(xyz,p,rd,meta[3])
            samples={}
            for k in CHANNELS:
                if k=="focused":continue
                field=np.full(active.shape,np.nan)
                field[footprint]=np.where(focused["valid"],focused[k],np.nan)
                samples[k]=field
            t=(p["TxTime"][0]+p["TxTime"][-1])/2
            measured.append((samples,dict(collection_fraction=fraction,start_vector=v,
                    midpoint_utc=(epoch+timedelta(seconds=float(t))).isoformat(),**rd["aq"])))
            print(fraction,int(focused["valid"].sum()),flush=True)
        bytes_read=sources.total_read
    finally:
        sources.close()
    valid=footprint.copy()
    for fields,_ in measured:
        for k in CHANNELS:
            if k!="focused":valid&=np.isfinite(fields[k])&(fields[k]>0)
    assert (valid&water).sum()>100
    subsets={"single_at_midpoint":(2,),"mean_of_five":(0,1,2,3,4)}
    if not np.array_equal(valid,footprint):
        subsets["reference_single_common_only"]=()
    details={}
    for label,indices in subsets.items():
        path=cache/label;path.mkdir(exist_ok=True)
        report={}
        for k in CHANNELS:
            if k=="focused" or not indices:report[k]=np.where(valid,original[k],np.nan)
            else:
                vals=[measured[i][0][k] for i in indices]
                normalized=np.stack([v/np.median(v[water&valid]) for v in vals])
                report[k]=np.where(valid,np.mean(normalized,axis=0),np.nan)
        np.savez_compressed(path/"plane.npz",active=valid,spacing=original["spacing"],
                            xyz=original["xyz"],basis=original["basis"],**report)
        details[label]=dict(windows=len(indices) or 1,common_cells=int(valid.sum()))
    out.write_text(json.dumps(dict(per_window=[m for _,m in measured],archive_bytes=bytes_read,
           original_common_cells=int(footprint.sum()),all_window_common_cells=int(valid.sum()),
           unchanged_overlap=bool(np.array_equal(valid,footprint)),closed_broadcast=True,
           equal_weight_settings=details),indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("url");p.add_argument("cache",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();main(a.url,a.cache,a.out)
