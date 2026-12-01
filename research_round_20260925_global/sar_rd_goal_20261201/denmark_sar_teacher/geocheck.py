"""Verify the geocoded VH image at a fixed regular grid independent of broadcasts and detections."""
import json
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr
from evaluate import HERE,BASE,Transformer
sys.path.insert(0,str(HERE.parent/"denmark_focused_control"))
from reference import Grid


def main(work,image_info,output):
    info=json.loads(image_info.read_text())
    native=np.load(HERE.parent/"denmark_focused_control/private/amplitude.npy",mmap_mode="r")
    target=np.load(work/"VH_dB.npy",mmap_mode="r")
    physical=np.load(work/"VH_physical.npy",mmap_mode="r")
    geom=Grid(HERE.parent/"denmark_focused_control/private/annotation.xml")
    ys,xs=np.meshgrid(np.linspace(500,native.shape[0]-501,27).astype(int),
                      np.linspace(500,native.shape[1]-501,41).astype(int),indexing="ij")
    grid=np.column_stack((ys.flatten(),xs.flatten()))
    offsets=geom.forward(grid)
    tf=Transformer.from_crs(4326,info["epsg"],always_xy=True)
    east,north=tf.transform(offsets[:,0],offsets[:,1])
    a,_,c,_,e,f=info["affine"]
    rx=(east-c)/a-.5
    ry=(north-f)/e-.5
    rows=[]
    for (y,x),j,i in zip(grid,np.round(rx).astype(int),np.round(ry).astype(int)):
        if not (25<=i<target.shape[0]-25 and 25<=j<target.shape[1]-25):continue
        native_area=native[y-24:y+25,x-24:x+25]
        target_area=target[i-24:i+25,j-24:j+25].astype(np.float32)
        if not np.all(physical[i-24:i+25,j-24:j+25]):continue
        if np.any(target_area==-32768) or np.any(native_area==0):continue
        rows.append([np.median(native_area),np.median(target_area)])
    values=np.array(rows)
    rho=float(spearmanr(*values.T).statistic)
    shifted=float(spearmanr(values[:,0],np.roll(values[:,1],len(values)//2)).statistic)
    result=dict(native_lattice_shape=list(xs.shape),nominal_lattice_points=len(grid),
                jointly_full_neighborhoods=len(rows),median_window_width_px=49,
                median_native_amplitude_vs_median_utm_sigma0_dB_spearman=rho,
                half_list_roll_control_spearman=shifted,
                scope="Broad scene geocoding and radiometry diagnostic; no vessel, calibrated accuracy or fine geolocation reference")
    output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--work",type=Path,default=BASE/"production")
    p.add_argument("--image-info",type=Path,default=HERE/"image.json")
    p.add_argument("--output",type=Path,default=HERE/"geocheck.json")
    args=p.parse_args()
    main(args.work,args.image_info,args.output)
