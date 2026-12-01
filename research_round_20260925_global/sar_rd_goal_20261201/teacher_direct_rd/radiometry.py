"""Describe held-out common-pixel intensity distributions after the precommitted transforms; no model fitting."""
import numpy as np
from scipy.stats import spearmanr
from shapely.geometry import shape
from shapely.ops import transform

from mosaic import OUT,LOCAL,TEST,POLS,load,save,sources,focused_path,Affine,Transformer
import rasterio.features


def measure():
    master=focused_path(TEST)
    local=LOCAL/TEST
    meta=load(master/"image.json")
    grid=Affine(*meta["affine"])
    cover,_,_=sources(TEST)
    feature,=load(cover/"water_ne.geojson")["features"]
    sea=transform(Transformer.from_crs(4326,meta["epsg"],always_xy=True).transform,shape(feature["geometry"]))
    native=np.load(local/"support.npy",mmap_mode="r")
    measured=native[::8,::8]>0
    for pol in POLS:
        measured&=np.load(master/(pol+"_physical.npy"),mmap_mode="r")[::8,::8]
    # At this coarser diagnostic resolution, mask centres retain the exact chosen full-resolution centres.
    affine=grid*Affine.translation(.5-4,.5-4)*Affine.scale(8,8)
    measured&=rasterio.features.geometry_mask([sea],measured.shape,affine,invert=True)
    result=dict(day=TEST,posthoc_diagnostic=True,model_or_mapping_changes=0,stride_m=80,
        common_water_sample_centres=int(measured.sum()),percentiles=[.1,10,50,90,99,99.9],bands={})
    for pol in POLS:
        values={label:np.load(path/(pol+"_dB.npy"),mmap_mode="r")[::8,::8][measured].astype(np.float32)
                for label,path in (("unmapped",local/"raw"),("mapped",local),("focused",master))}
        assert all(np.isfinite(v).all() and (v!=-32768).all() for v in values.values())
        result["bands"][pol]=dict(percentile_values={k:np.percentile(v,result["percentiles"]).tolist() for k,v in values.items()},
            same_cell_rank_rho_with_focused={k:float(spearmanr(values[k],values["focused"]).statistic) for k in ("unmapped","mapped")})
    save(OUT/"radiometry.json",result)


if __name__=="__main__":
    measure()
