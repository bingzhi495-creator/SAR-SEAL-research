"""Check every archived reference and the entire 200 m matching neighborhood in both channels."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from scipy.spatial import cKDTree
from evaluate import HERE,BASE,xyz,Transformer


def main(work,image_info,metrics,output):
    info=json.loads(image_info.read_text())
    report=json.loads(metrics.read_text())
    vv,vh=[np.load(work/f"{p}_dB.npy",mmap_mode="r") for p in ("VV","VH")]
    positive=[np.load(work/f"{p}_physical.npy",mmap_mode="r") for p in ("VV","VH")]
    assert all(mask.shape==vv.shape for mask in positive)
    a,b,c,d,e,f=info["affine"]
    assert a==10 and e==-10 and b==d==0
    ij_to_geo=Transformer.from_crs(info["epsg"],4326,always_xy=True)
    geo_to_ij=Transformer.from_crs(4326,info["epsg"],always_xy=True)
    alerts=np.load(work/"detections.npz")
    lon,lat=ij_to_geo.transform(c+a*(alerts["col"]+.5),f+e*(alerts["row"]+.5))
    pts=np.array([xyz(la,lo) for la,lo in zip(lat,lon)])
    result={}
    for sec in (30,60):
        records=json.loads((HERE.parent/f"denmark_focused_control/private/anonymous_{sec}.json").read_text())
        geo=np.array([pos for _,pos in records])
        re,rn=geo_to_ij.transform(geo[:,0],geo[:,1])
        center,full,observed,observed_full=[],[],[],[]
        for east,north in zip(re,rn):
            rx,ry=(east-c)/a,(north-f)/e
            x,y=int(np.floor(rx)),int(np.floor(ry))
            inside=0<=y<vv.shape[0] and 0<=x<vv.shape[1]
            center.append(inside and vv[y,x]!=-32768 and vh[y,x]!=-32768)
            observed.append(inside and all(mask[y,x] for mask in positive))
            iy,ix=np.mgrid[y-21:y+22,x-21:x+22]
            circle=(ix+.5-rx)**2+(iy+.5-ry)**2<=20**2
            px,py=ix[circle],iy[circle]
            inside=np.all((px>=0)&(py>=0)&(py<vv.shape[0])&(px<vv.shape[1]))
            full.append(inside and np.all(vv[py,px]!=-32768) and np.all(vh[py,px]!=-32768))
            observed_full.append(inside and all(mask[py,px].all() for mask in positive))
        center=np.array(center,dtype=bool)
        full=np.array(full,dtype=bool)
        observed=np.array(observed,dtype=bool)
        observed_full=np.array(observed_full,dtype=bool)
        assert sum(center)==report["references"][str(sec)]["known_on_valid_both_channels"]
        refs=np.array([xyz(la,lo) for lo,la in geo])
        tree=cKDTree(refs)
        row=dict(total=len(geo),file_valid_at_center=int(center.sum()),file_valid_full_200m=int(full.sum()),
                 positive_linear_dual_at_center=int(observed.sum()),positive_linear_dual_full_200m=int(observed_full.sum()))
        for mode,keep in (("all_objects",np.ones(len(pts),dtype=bool)),("classified_vessel",alerts["vessel"])):
            used=set()
            for i in np.argsort(-alerts["center"],kind="stable"):
                if not keep[i]:continue
                remaining=[k for k in tree.query_ball_point(pts[i],200) if k not in used]
                if remaining:used.add(min(remaining,key=lambda k:np.linalg.norm(pts[i]-refs[k])))
            assert len(used)==report["references"][str(sec)][mode]["matched"]
            idx=np.array(sorted(used),dtype=int)
            row[mode]=dict(matched_all=len(used),matched_file_valid_center=int(center[idx].sum()),
                           matched_file_valid_full_200m=int(full[idx].sum()),
                           matched_positive_linear_center=int(observed[idx].sum()),
                           matched_positive_linear_full_200m=int(observed_full[idx].sum()))
        result[str(sec)]=row
    output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--work",type=Path,default=BASE)
    p.add_argument("--image-info",type=Path,default=HERE/"image.json")
    p.add_argument("--metrics",type=Path,default=HERE/"result.json")
    p.add_argument("--output",type=Path,default=HERE/"support.json")
    args=p.parse_args()
    main(args.work,args.image_info,args.metrics,args.output)
