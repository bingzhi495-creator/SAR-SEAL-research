"""Independent finite-cell, neighborhood, center-location and measured-area checks for Finland."""
import numpy as np
from scipy import ndimage
import shapely
from shapely.ops import transform
from pyproj import Transformer
from map_fi import regions
from sensor_fi import HERE,CACHE,read,write


def main():
    rec=read(HERE/"grid_3.json");corepoly=shapely.from_wkb((CACHE/"domain_3.wkb").read_bytes())
    sea,_=regions()
    to_ll=Transformer.from_crs(3035,4326,always_xy=True);to_xy=Transformer.from_crs(4326,3035,always_xy=True)
    dense=transform(to_xy.transform,shapely.segmentize(sea,.001))
    rows=[]
    for part in rec["parts"]:
        with np.load(CACHE/"3"/("sea_"+part["suffix"]+".npz"),allow_pickle=False) as z:
            mask,core,xy=z["mask"],z["core"],z["xy"]
            assert mask.sum()==len(xy) and np.isfinite(xy).all()
            assert all(np.array_equal(mask,np.isfinite(z[k])&(z[k]>0)) for k in ("power","reference"))
            filt=np.ones((13,13),dtype="i4");filt[4:9,4:9]=0
            valid=ndimage.minimum_filter(mask.astype("i4"),size=3,mode="constant",cval=0)>0
            count=ndimage.convolve(mask.astype("i4"),filt,mode="constant",cval=0)
            assert np.array_equal(core,valid&(count>=100))
            selected=xy[core[mask]]
            lon,lat=to_ll.transform(*selected.T)
            inside=shapely.contains_xy(sea,lon,lat)
            assert shapely.contains_xy(corepoly,*selected.T).all()
            lattice=np.full(mask.shape+(2,),np.nan);lattice[mask]=xy
            steps=[]
            for axis in (0,1):
                d=np.linalg.norm(np.diff(lattice,axis=axis),axis=2)
                finite=d[np.isfinite(d)]
                if finite.size:steps.append(np.percentile(finite,[0,50,100]).tolist())
            rows.append(dict(suffix=part["suffix"],independent_core_count=len(selected),
                             center_outside_nominal_water=int(np.sum(~inside)),row_col_spacing_min_median_max_m=steps))
    assert corepoly.is_valid and abs(corepoly.area/1.e6-rec["group_area_km2"])<1.e-8
    write(HERE/"ground_verification.json",dict(area_km2=corepoly.area/1e6,independent_core_count=sum(r["independent_core_count"] for r in rows),
       grid_outline_outside_nominal_km2=corepoly.difference(dense).area/1e6,
       nominal_water_area_densified_km2=dense.area/1e6,parts=rows,read_ship_references=False))


if __name__=="__main__":
    main()
