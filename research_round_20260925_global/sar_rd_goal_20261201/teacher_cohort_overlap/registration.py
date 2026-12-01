"""Check native-to-terrain-corrected VV image alignment on a fixed lattice without any annotations of targets."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"denmark_sar_teacher/private/geodeps"))
from affine import Affine
from pyproj import Transformer
import rasterio
from rasterio.windows import Window
sys.path.insert(0,str(ROOT/"denmark_focused_control"))
from reference import Grid


def blocks(values):
    return values.reshape(12,8,12,8).mean(axis=(1,3))


def quantiles(values):
    return dict(zip(("p10","median","p90"),map(float,np.quantile(values,(.1,.5,.9)))))


def inspect(day,variant):
    data=HERE/"private"/day
    raw=data/"product.SAFE"
    projection=data/"official" if variant=="official" else data
    xml,=(raw/"annotation").glob("*-vv-*.xml")
    image_file,=(raw/"measurement").glob("*-vv-*.tiff")
    lookup=Grid(xml)
    metadata=json.loads((projection/"image.json").read_text())
    projector=Transformer.from_crs(4326,metadata["epsg"],always_xy=True)
    inv=~Affine(*metadata["affine"])
    proc=np.load(projection/"VV_dB.npy",mmap_mode="r")
    grid=np.stack(np.meshgrid(np.arange(96),np.arange(96),indexing="ij"),axis=-1)
    aligned=[]
    rotated=[]
    means=[]
    skips={"invalid":0,"constant":0}
    with rasterio.open(image_file) as native:
        if (native.height,native.width)!=(lookup.h,lookup.w):
            raise ValueError("Source annotation and image dimensions differ")
        for cy in np.linspace(.05,.95,11):
            for cx in np.linspace(.05,.95,11):
                y,x=int(cy*(lookup.h-1))-48,int(cx*(lookup.w-1))-48
                radar=native.read(1,window=Window(x,y,96,96)).astype(np.float32)
                station=lookup.forward((grid+[y,x]).reshape(-1,2))[:,:2]
                east,north=projector.transform(station[:,0],station[:,1])
                xx,yy=inv*(east,north)
                yy,xx=np.floor(yy).astype(int),np.floor(xx).astype(int)
                if yy.min()<0 or xx.min()<0 or yy.max()>=proc.shape[0] or xx.max()>=proc.shape[1]:
                    skips["invalid"]+=1
                    continue
                decibels=np.asarray(proc[yy,xx],dtype=np.float32).reshape(96,96)
                if (decibels<=-32760).any() or not radar.any():
                    skips["invalid"]+=1
                    continue
                left=blocks(radar**2)
                right=blocks(10**(decibels/10))
                if not (left.ptp()>0 and right.ptp()>0):
                    skips["constant"]+=1
                    continue
                aligned.append(float(spearmanr(left.ravel(),right.ravel()).statistic))
                rotated.append(float(spearmanr(left.ravel(),right[::-1,::-1].ravel()).statistic))
                means.append((left.mean(),right.mean()))
    return dict(date=day,variant=variant,native_window_width_pixels=96,native_pool_side_pixels=8,
        requested_windows=121,used_windows=len(means),excluded=skips,
        across_window_mean_power_rank_correlation=float(spearmanr(*np.asarray(means).T).statistic),
        within_window_aligned_rank_correlation=quantiles(aligned),
        within_window_180_degree_control_rank_correlation=quantiles(rotated),
        aligned_exceeds_rotated_windows=int((np.asarray(aligned)>rotated).sum()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("day",choices=("20200719","20200724"))
    parser.add_argument("--variant",choices=("legacy","official"),default="legacy")
    p=parser.parse_args()
    result=inspect(p.day,p.variant)
    (HERE/f"registration_{p.variant}_{p.day}.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result)
