"""Check timing against actual training RC and SLC intensities, without reading target annotations."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter1d

from rc_geolocation import ChipGeometry


def intensity(array):
    power=(np.abs(array).astype("float64")**2).reshape(len(array),64,8).mean(axis=2)
    return np.minimum(power,np.quantile(power,.997,axis=0))+1.e-10


def normalized(columns):
    centered=columns-columns.mean(axis=0)
    return centered/np.maximum(np.sqrt(centered.var(axis=0)),1.e-7)


def correlations(rc,slc,g):
    measured=np.log(gaussian_filter1d(intensity(rc),20,axis=0))
    template=np.log(gaussian_filter1d(intensity(slc),g.aperture/g.slope/4,axis=0))
    pulse=np.arange(32,len(rc)-32,4)
    physical=g.focused(pulse,0)[0]
    nominal=g.focused_label(pulse,0)[0]
    valid=(physical>=0)&(nominal>=0)&(physical<511)&(nominal<511)
    def correlate(row):
        s=np.stack([np.interp(row[valid],np.arange(512),v) for v in template.T],axis=1)
        return float(np.mean(normalized(s)*normalized(measured[pulse[valid]])))
    return correlate(physical),correlate(nominal)


def summary(pairs):
    x=np.array(pairs)
    return {"n":len(x),"physical_mean":float(x[:,0].mean()),"nominal_mean":float(x[:,1].mean()),
            "physical_median":float(np.median(x[:,0])),"nominal_median":float(np.median(x[:,1])),
            "higher_correlation_after_correction":int(np.sum(x[:,0]>x[:,1]))}


def index(files):
    return {int(re.search(r"VD_(\d+)",p.name).group(1)):p for p in files}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--safe",type=Path,required=True)
    cli.add_argument("--rc-dirs",type=Path,nargs="+",required=True)
    cli.add_argument("--slc-dir",type=Path,required=True)
    cli.add_argument("--cohort",type=Path,help="Read training patch IDs from a previous output")
    cli.add_argument("--summary",type=Path,required=True)
    args=cli.parse_args()
    rc=index(p for root in args.rc_dirs for p in root.glob("*_rescaled.npy"))
    slc=index(args.slc_dir.glob("*.tiff"))
    fixed=json.loads(args.cohort.read_text())["training_patch_ids"] if args.cohort else None
    ids=fixed if fixed is not None else sorted(slc.keys() & rc.keys())
    used, pairs=[],defaultdict(list)
    for idx in ids:
        x=np.load(rc[idx],mmap_mode="r",allow_pickle=False)
        p=ET.parse(rc[idx].parent / f"DB_OPENSAR_VD_{idx}.xml").getroot()
        g=ChipGeometry.from_metadata(p,args.safe,x.shape)
        if g.clipped_origin:
            pairs[p.findtext("SARData/SARProduct")].append(correlations(x,tifffile.imread(slc[idx]),g))
            used.append(idx)
    if fixed is not None and used != fixed:
        raise ValueError("Frozen image-pair cohort missing")
    result={"scope":"training only; real co-acquired unlabeled intensities; cropped-origin patches",
            "training_patch_ids":used,"per_acquisition":{k:summary(v) for k,v in pairs.items()},
            "pooled":summary([p for group in pairs.values() for p in group])}
    args.summary.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf8")
