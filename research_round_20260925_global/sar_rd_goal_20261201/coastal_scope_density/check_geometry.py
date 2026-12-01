"""Check shoreline distances using a tree of individual vector segments on held cells and all scored positions."""
from pathlib import Path
import argparse
import csv
import numpy as np
import shapely
from shorelines import HERE,ROOT,LAYERS,scan,load_maps,point_classes
from breakdown import DAYS,MODELS,CUTS,later_score,ref_xy


def main(data):
    result={}
    for day in DAYS:
        maps,aff,proj,inv,margin=load_maps(day)
        archive=data/"dense_polar_channels"/day
        points=[]
        for name in scan.read(archive/"grid.json")["files"]:
            with np.load(archive/name) as f:
                r,c=f["offset"];sr,sc,h,w=f["core"]
                rr,cc=np.where(f["domain"][sr:sr+h,sc:sc+w])
            ix=np.linspace(0,len(rr)-1,min(64,len(rr)),dtype=int)
            points.extend(zip(*aff_array(aff,c+sc+cc[ix]+.5,r+sr+rr[ix]+.5)))
        original,_,_,_,_=later_score.get_refs(day,data/"dense_later_replay"/day)
        points.extend(zip(*ref_xy(original,proj)))
        locks=scan.read(HERE.parent/"peak_aligned_identity/thresholds.json")["locks"]
        with np.load(data/"peak_aligned_identity"/f"{day}_calls.npz") as bank:
            for method in MODELS:
                raw=bank[method]
                cutoffs=[locks[method][c] for c in CUTS if locks[method][c] is not None]
                subset=raw[raw[:,0]>=min(cutoffs)]
                points.extend(zip(*aff_array(aff,subset[:,2]+.5,subset[:,1]+.5)))
        coords=np.unique(np.asarray(points),axis=0)
        sampled=shapely.points(coords)
        answers={}
        for layer,land in maps.items():
            segs=[]
            for part in shapely.get_parts(land):
                for ring in shapely.get_rings(part):
                    a=shapely.get_coordinates(ring)
                    segs.extend(np.stack((a[:-1],a[1:]),axis=1))
            tree=shapely.STRtree(shapely.linestrings(np.asarray(segs)))
            (ix,_),distance=tree.query_nearest(sampled,return_distance=True,all_matches=False)
            assert np.array_equal(ix,np.arange(len(coords)))
            is_land=shapely.intersects_xy(land,*coords.T)
            labels=np.where(is_land,2,np.where(distance<=2000,1,0))
            expected,d=point_classes(land,*coords.T)
            assert np.array_equal(labels,expected)
            err=float(np.max(np.abs(np.where(is_land,0,distance)-d)))
            assert err<1e-6
            answers[layer]=dict(point_class_comparisons=len(coords),maximum_linear_distance_difference_m=err)
        with (ROOT/"later_acquisitions"/day/"private/source.csv").open(encoding="utf-8-sig",newline="") as f:
            fields=csv.DictReader(f).fieldnames
        result[day]=dict(maps=answers,reference_file_has_port_field=any("port" in k or "harbor" in k or "harbour" in k for k in fields),
                       outside_clipping_boundary_clearance_m=margin)
    scan.dump(HERE/"geometry_verification.json",result)


def aff_array(aff,cols,rows):
    return aff*(cols,rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    main(p.parse_args().data)
