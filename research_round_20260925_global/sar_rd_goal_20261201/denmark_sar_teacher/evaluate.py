"""Apply the fixed submission thresholds and aggregate one-to-one historical AIS associations."""
from collections import Counter
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE=Path(__file__).resolve().parent
BASE=HERE/"private"
sys.path.insert(0,str(BASE/"geodeps"))
from pyproj import Transformer
sys.path.insert(0,str(HERE.parent))
from score_ground import xyz


def detections(c,v,scratch):
    h,w=c.shape
    dilated=np.memmap(scratch/"dilated.dat",mode="w+",dtype=np.uint8,shape=(h,w))
    for lo in range(0,h,128):
        hi=min(lo+128,h)
        left=max(0,lo-1)
        local=ndimage.binary_dilation(c[left:min(hi+1,h)]>100,iterations=1)
        dilated[lo:hi]=local[lo-left:hi-left]
    labels=np.memmap(scratch/"labels.dat",mode="w+",dtype="int32",shape=(h,w))
    number=ndimage.label(dilated,structure=np.ones((3,3),dtype=bool),output=labels)
    sums=np.zeros((6,number+1),np.float64)
    for lo in range(0,h,128):
        hi=min(lo+128,h)
        y,x=np.nonzero(labels[lo:hi])
        loc=labels[lo:hi][y,x]
        if len(loc)==0:continue
        amp=v[lo:hi][y,x]
        values=(None,y+lo,x,c[lo:hi][y,x],amp,amp>100)
        for j,z in enumerate(values):
            sums[j]+=np.bincount(loc,weights=z,minlength=number+1)
    n,sy,sx,sc,sv,nv=sums[:,1:]
    assert np.all(n>0)
    return (sy/n).astype(int),(sx/n).astype(int),sc/n,(nv>8)|(sv/n>90)


def main(work,image_info,summary):
    c,v=[np.load(work/(n+".npy"),mmap_mode="r") for n in ("center","vessel")]
    yy,xx,strength,flag=detections(c,v,work)
    info=json.loads(image_info.read_text())
    a,b,c,d,e,f=info["affine"]
    east=c+a*(xx+.5)+b*(yy+.5)
    north=f+d*(xx+.5)+e*(yy+.5)
    tf=Transformer.from_crs(info["epsg"],4326,always_xy=True)
    lon,lat=tf.transform(east,north)
    # Confidence field in the submitted CSV is constant. Mean center breaks ties here.
    pts=np.array([xyz(la,lo) for la,lo in zip(lat,lon)],dtype=float).reshape(-1,3)
    np.savez(work/"detections.npz",row=yy,col=xx,center=strength,vessel=flag)
    valid=np.load(work/"VH_dB.npy",mmap_mode="r")[yy,xx]!=-32768
    masks=[np.load(work/f"{p}_physical.npy",mmap_mode="r") for p in ("VV","VH")]
    physical=masks[0][yy,xx]&masks[1][yy,xx]
    result=dict(all_center_objects=int(len(flag)),classified_vessel=int(flag.sum()),
                on_valid_vh_pixel=int(valid.sum()),vessel_on_valid_vh=int((valid&flag).sum()),
                on_positive_linear_support_both=int(physical.sum()),vessel_on_positive_linear_support_both=int((physical&flag).sum()),
                association="one-to-one 200 m in ECEF, descending component mean center then nearest available known reference",
                precision=None,false_alarms_per_km2=None,references={})
    for sec in (30,60):
        rows=json.loads((HERE.parent/f"denmark_focused_control/private/anonymous_{sec}.json").read_text())
        refs=np.array([xyz(la,lo) for _,(lo,la) in rows])
        tree=cKDTree(refs)
        assert b==d==0
        to_grid=Transformer.from_crs(4326,info["epsg"],always_xy=True)
        re,rn=to_grid.transform(*zip(*(pos for _,pos in rows)))
        ry=np.floor((np.array(rn)-f)/e).astype(int)
        rx=np.floor((np.array(re)-c)/a).astype(int)
        vh=np.load(work/"VH_dB.npy",mmap_mode="r")
        vv=np.load(work/"VV_dB.npy",mmap_mode="r")
        inside=(ry>=0)&(rx>=0)&(ry<vh.shape[0])&(rx<vh.shape[1])
        bounded=inside.copy()
        bounded[inside]=(vh[ry[inside],rx[inside]]!=-32768)&(vv[ry[inside],rx[inside]]!=-32768)
        result["references"][str(sec)]={"known_on_valid_both_channels":int(bounded.sum())}
        for mode,keep in (("all_objects",np.ones(len(flag),dtype=bool)),("classified_vessel",flag)):
            matched=set()
            duplicate=0
            dist=[]
            for i in np.argsort(-strength,kind="stable"):
                if not keep[i]:continue
                candidates=tree.query_ball_point(pts[i],r=200)
                remaining=[k for k in candidates if k not in matched]
                if remaining:
                    k=min(remaining,key=lambda j:np.linalg.norm(pts[i]-refs[j]))
                    matched.add(k)
                    dist.append(float(np.linalg.norm(pts[i]-refs[k])))
                elif candidates:duplicate+=1
            graph=tree.sparse_distance_matrix(cKDTree(pts[keep]),200,output_type="coo_matrix").tocsr()
            optimal=int(np.count_nonzero(maximum_bipartite_matching(graph,perm_type="column")!=-1))
            if len(matched)>optimal:raise ValueError("Greedy matches exceed maximum cardinality")
            result["references"][str(sec)][mode]=dict(known=len(refs),matched=len(matched),
                conditional_recall=len(matched)/len(refs),duplicate_near_reference=duplicate,
                unassociated_identity_unknown=int(keep.sum())-len(matched)-duplicate,
                maximum_bipartite_matching_count=optimal,
                by_known_category=dict(Counter(rows[k][0] for k in matched)),
                median_match_distance_m=float(np.median(dist)) if dist else None)
    summary.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--work",type=Path,default=BASE)
    parser.add_argument("--image-info",type=Path,default=HERE/"image.json")
    parser.add_argument("--summary",type=Path,default=HERE/"result.json")
    args=parser.parse_args()
    main(args.work,args.image_info,args.summary)
