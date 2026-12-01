"""Compare both complete native Sigma0 rasters between independent SNAP runs."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from project import rasterio, Window


def bands(path):
    return [node.findtext("BAND_NAME") for node in ElementTree.parse(path/"ground.dim").findall(".//Spectral_Band_Info")]


def compare(first, second):
    report={"reduced_graph_bands":bands(first),"reference_flag_graph_bands":bands(second),"channels":{}}
    for pol in ("VV","VH"):
        file=Path("ground.data")/f"Sigma0_{pol}.img"
        with rasterio.open(first/file) as a,rasterio.open(second/file) as b:
            assert (a.shape,a.crs,a.transform,a.dtypes)==(b.shape,b.crs,b.transform,b.dtypes)
            difference=0
            maximum=0.
            count=0
            for start in range(0,a.height,128):
                window=Window(0,start,a.width,min(128,a.height-start))
                left=a.read(1,window=window)
                right=b.read(1,window=window)
                unequal=left!=right
                if unequal.any():
                    maximum=max(maximum,float(np.max(np.abs(left[unequal]-right[unequal]))))
                    difference+=int(unequal.sum())
                count+=left.size
            report["channels"][pol]=dict(shape=list(a.shape),dtype=a.dtypes[0],pixels=count,
                                         unequal_pixels=difference,maximum_absolute_difference=maximum)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("base",type=Path)
    parser.add_argument("reference",type=Path)
    parser.add_argument("summary",type=Path)
    args=parser.parse_args()
    output=compare(args.base,args.reference)
    args.summary.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
