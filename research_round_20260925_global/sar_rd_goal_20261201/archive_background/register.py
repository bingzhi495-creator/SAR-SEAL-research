"""Evaluate fixed land textures on a regular lattice without any ship or detector locations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.stats import spearmanr
from shapely.geometry import Point,shape

from source import LOCAL,ROOT,OUT,DAYS,read,save
from raster import VH,historical,mosaic,Transformer
import sys
sys.path.insert(0,str(ROOT/"tools_local"))
sys.path.insert(0,str(ROOT/"denmark_focused_control"))
from offset import water_mask


def summary(day):
    inv=read(LOCAL/"inventory.json")[day]
    histories,epsg=historical(day)
    raw=VH(inv["current"],epsg,ROOT/"teacher_cohort_overlap/private"/day/"product.SAFE")
    footprint=shape(inv["current"]["outline"])
    save(OUT/("geocheck_"+day+".json"),land_check(raw,histories,epsg,footprint))


def land_check(raw,histories,epsg,footprint):
    bounds=footprint.bounds
    land=water_mask(bounds)
    xx=np.linspace(bounds[0],bounds[2],25)
    yy=np.linspace(bounds[1],bounds[3],19)
    points=[(x,y) for y in yy for x in xx if footprint.covers(Point(x,y)) and land.covers(Point(x,y))]
    if len(points)>30:
        points=[points[i] for i in np.linspace(0,len(points)-1,30).astype(int)]
    if not points:raise ValueError("No mapped land controls")
    lo,la=np.asarray(points).T
    east,north=Transformer.from_crs(4326,epsg,always_xy=True).transform(lo,la)
    y,x=np.mgrid[-15:16,-15:16]
    offsets=np.stack((x.ravel()*20.,y.ravel()*20.),axis=1)
    present=raw.sample(east,north,offsets).reshape(-1,31,31)
    result={}
    def pooled(a):
        return a.reshape(7,3,7,3).mean(axis=(1,3)).ravel()
    for idx,hist in enumerate(histories):
        prior=mosaic(hist,east,north,offsets).reshape(-1,31,31)
        valid=[]
        for a,b in zip(present,prior):
            if not np.isfinite(a[5:26,5:26]).all() or not np.isfinite(b).all():continue
            target=pooled(a[5:26,5:26])
            current=pooled(b[5:26,5:26])
            if np.ptp(target)<1 or np.ptp(current)<1:continue
            aligned=spearmanr(target,current).statistic
            rotated=spearmanr(target,current[::-1]).statistic
            shifted=spearmanr(target,pooled(b[5:26,10:31])).statistic
            offsets={}
            for iy in (-4,-2,0,2,4):
                for ix in (-4,-2,0,2,4):
                    offsets[(iy,ix)]=spearmanr(target,pooled(b[5+iy:26+iy,5+ix:26+ix])).statistic
            shift=max(offsets,key=lambda ij:offsets[ij])
            valid.append([aligned,rotated,shifted,20*np.hypot(*shift)])
        if not valid:raise ValueError("No independent covered land control patches")
        vals=np.array(valid)
        result[str(idx+1)]=dict(regular_land_centres=len(points),used_complete_textured_land_windows=len(valid),
            median_within_patch_rank_correlation=float(np.median(vals[:,0])),
            median_180degree_rank_correlation=float(np.median(vals[:,1])),
            median_100m_east_shift_rank_correlation=float(np.median(vals[:,2])),
            median_best_discrete_offset_m=float(np.median(vals[:,3])),aligned_above_rotation=int((vals[:,0]>vals[:,1]).sum()))
        offsets=np.stack((x.ravel()*20.,y.ravel()*20.),axis=1)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("day",choices=DAYS)
    summary(parser.parse_args().day)
