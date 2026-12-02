"""Project S1B IW1 VV into the fixed Finnish water region before historical association."""
import argparse
import sys
import numpy as np
from scipy import ndimage
from scipy.stats import spearmanr
import shapely
from shapely.geometry import shape
from shapely.ops import unary_union
from pyproj import Transformer

from sensor_fi import HERE,DATA,CACHE,ROOT,S3,BASE,read,write,annotation_files,orbit,prescription,setup_helpers
sys.path.insert(0,str(HERE.parent/"norway_rd_search"))
import map as library
library.map_pass.CACHE=CACHE
sys.path.insert(0,str(ROOT/"denmark_rd_blind_search"))
from search import domain_geometry,ring_sum


def regions():
    footprint=shape(read(CACHE.parent/"selected_geometry.json"))
    zone,=[f for f in read(DATA/"independent_public_coastal_pairs/zones.bin")["features"] if int(f["properties"]["mrgid"])==5676]
    national=shapely.make_valid(shape(zone["geometry"])).intersection(footprint)
    ocean=unary_union([shapely.make_valid(shape(f["geometry"])).intersection(footprint) for f in
                       read(DATA/"independent_pass_inventory/catalog_cache/ocean.json")["features"]])
    return national.intersection(ocean),footprint.difference(ocean)


def main(terrain):
    setup_helpers()
    g=3
    rec=read(HERE/"extension.json")["selection"]
    assert g==rec["group"] and rec["swath"]=="IW1"
    power=np.load(CACHE/"3/power.npy",mmap_mode="r",allow_pickle=False)
    clock=read(CACHE/"3/clock.json")
    packets=read(CACHE/"3/headers.json")["attributes"]["metadata"]
    assert power.shape[:2]==(85,64) and len(clock["centres_s"])==85
    assert len(packets)==rec["raw_pulses"]
    _,orb=orbit()
    sea,land=regions();parts=[];areas=[]
    convert=Transformer.from_crs(4978,3035,always_xy=True)
    for xml in annotation_files():
        name=xml.parent.name;suffix=name[-4:]
        url=S3+BASE+name+"/measurement/iw-vv.tiff"
        data=library.subsample(xml,land if terrain=="land" else sea,lambda r,c:library.intensity(url,r,c))
        if data is None:continue
        raw_valid,xyz,focus,_,_=data
        if not raw_valid.any():continue
        params=prescription(packets,xml)
        assert params["instrument_model"].startswith("S1B_") and power.shape[-1]==packets[0]["samples_per_line"]-round(params["fs"]*packets[0]["tx_pulse_length"])+1
        if terrain=="land":
            sampled=np.linspace(0,xyz.shape[1]-1,min(4096,xyz.shape[1]),dtype=int)
            xyz=xyz[:,sampled]
        fields,support=library.project(power,{"xyz":xyz},clock,params,return_support=True,orbit=orb)
        keep=(support>0)&np.isfinite(fields).all(axis=0)&(fields[0]>0)
        if not np.any(keep):continue
        record=dict(suffix=suffix,common=int(keep.sum()),without_range_support=int(np.count_nonzero(support==0)),
            support_all_85=int(np.count_nonzero(support==85)),range_origin_s=params["physical_range_origin_s"],
            matched_instrument=params["instrument_model"])
        if terrain=="land":
            obs=focus[raw_valid][sampled][keep]
            record["spearman_with_grd"]={name:float(spearmanr(f[keep],obs).statistic) for name,f in zip(
                             ("signed","opposite","permuted_doppler_bins","frequency_marginal"),fields)}
        else:
            mask=np.zeros_like(raw_valid);mask[raw_valid]=keep
            observed=np.full(mask.shape,np.nan);observed[mask]=fields[0,keep]
            focus[~mask]=np.nan
            core=ndimage.binary_erosion(mask,np.ones((3,3)),border_value=0)&(ring_sum(mask.astype("i4"))>=100)
            xy=np.stack(convert.transform(*xyz[:,keep].mean(axis=0).T)[:2],axis=1)
            points=np.full(mask.shape+(2,),np.nan);points[mask]=xy
            poly,area=domain_geometry(points,core)
            assert poly.is_valid and abs(poly.area-area)<max(1e-3,.001*area)
            record.update(shape=list(mask.shape),search_core=int(core.sum()),core_area_km2=poly.area/1e6)
            out=CACHE/"3"/("sea_"+suffix+".npz")
            np.savez(out.with_suffix(".partial.npz"),mask=mask,core=core,power=observed,reference=focus,xy=xy)
            out.with_suffix(".partial.npz").replace(out)
            areas.append(poly)
        parts.append(record)
    result=dict(group=g,platform="S1B",polarization="VV",epsg=3035,pixel_step=12,center_subpoints=4,used_references=False,parts=parts)
    if terrain=="sea":
        assert parts and sum(v["search_core"] for v in parts)>0
        poly=unary_union(areas);assert poly.is_valid and poly.area>0
        (CACHE/"domain_3.wkb").write_bytes(poly.wkb)
        result.update(group_area_km2=poly.area/1e6,common_finite_cells=sum(v["common"] for v in parts),
            searched_cells=sum(v["search_core"] for v in parts))
    write(HERE/("grid_3.json" if terrain=="sea" else "land_3.json"),result)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("terrain",choices=("land","sea"))
    main(p.parse_args().terrain)
