"""Produce a stable common-support grid for each member, including explicit empty outcomes."""
import argparse
from functools import lru_cache
import sys
import numpy as np
from scipy import ndimage
from shapely.geometry import shape,Polygon
from shapely.ops import unary_union
from pyproj import Transformer

from intake_physical import HERE,DATA,CACHE,SOURCE_DIR,ROOT,GROUPS,read,write,water,acquire,link_file
from swath_geometry import four_points,prescription,annotation_files
from sensor_fi import orbit,setup_helpers
import map_pass
map_pass.CACHE=CACHE
from project import project
sys.path.insert(0,str(ROOT/"denmark_rd_blind_search"))
from search import domain_geometry,ring_sum


@lru_cache(maxsize=1)
def common():
    setup_helpers()
    xmls=annotation_files()
    _,orb=orbit()
    footprints=read(CACHE/"footprints.geojson")["features"]
    polys={f["properties"]["group"]:shape(f["geometry"]) for f in footprints}
    return xmls,orb,polys,Transformer.from_crs(4978,3035,always_xy=True)


def compute(g):
    assert g in GROUPS
    d=CACHE/str(g);d.mkdir(exist_ok=True)
    spec,=[r for r in read(HERE/"source_roster.json")["groups"] if r["group"]==g]
    meas=read(HERE/f"signal_{g}.json")
    headers=read(d/"headers.json")["attributes"]["metadata"];clock=read(d/"clock.json")
    values=np.load(d/"power.npy",mmap_mode="r",allow_pickle=False)
    xmls,orb,footprints,transform=common();area=footprints[g].intersection(water())
    assert list(values.shape)==meas["power_shape"] and values.shape[0]==len(clock["centres_s"]) and values.shape[1]==64
    pieces=[];parts=[];excluded=[];recipes={}
    for xml in xmls:
        suffix=xml.parent.name[-4:]
        grid=four_points(xml,spec["swath"],area,map_pass.intensity)
        if grid is None:
            excluded.append(dict(suffix=suffix,reason="no compatible swath and geographic grid"))
            continue
        valid,xyz,focus=grid
        if not valid.any():
            excluded.append(dict(suffix=suffix,reason="no four positive water subpoints"));continue
        rule=prescription(headers,xml,spec["swath"])
        assert values.shape[-1]==headers[0]["samples_per_line"]-round(rule["fs"]*headers[0]["tx_pulse_length"])+1
        assert abs(rule["fs"]-meas["fc_sample_rate_hz"])<1.e-4
        recipes[suffix]=rule
        # For the original member use the already verified observations and recheck all support/axes.
        if g==3:
            original=SOURCE_DIR/"private/3"/f"sea_{suffix}.npz"
            link_file(original,d/f"sea_{suffix}.npz")
            with np.load(original) as source:
                mask,core,xy,power=source["mask"],source["core"],source["xy"],source["power"]
                assert np.array_equal(mask,valid) and np.array_equal(source["reference"][mask],focus[mask])
                sampled=np.linspace(0,xyz.shape[1]-1,min(128,xyz.shape[1]),dtype=int)
                trial,support=project(values,{"xyz":xyz[:,sampled]},clock,rule,return_support=True,orbit=orb)
                assert np.allclose(trial[0],power[mask][sampled],rtol=1.e-9,atol=0) and np.all(support==len(values))
            nfull=int(mask.sum());nzero=0
        else:
            field,support=project(values,{"xyz":xyz},clock,rule,return_support=True,orbit=orb)
            keep=(support>0)&np.isfinite(field).all(axis=0)&(field[0]>0)
            if not keep.any():
                excluded.append(dict(suffix=suffix,reason="no measured range/frequency window support"));continue
            mask=np.zeros_like(valid);mask[valid]=keep
            power=np.full(mask.shape,np.nan);power[mask]=field[0,keep];focus[~mask]=np.nan
            core=ndimage.binary_erosion(mask,np.ones((3,3)),border_value=0)&(ring_sum(mask.astype("i4"))>=100)
            xy=np.stack(transform.transform(*xyz[:,keep].mean(axis=0).T)[:2],axis=1)
            nfull=int(np.sum(support==len(values)));nzero=int(np.sum(support==0))
            out=d/f"sea_{suffix}.npz"
            np.savez(out.with_suffix(".partial.npz"),mask=mask,core=core,power=power,reference=focus,xy=xy)
            out.with_suffix(".partial.npz").replace(out)
        pos=np.full(mask.shape+(2,),np.nan);pos[mask]=xy
        poly,cellarea=domain_geometry(pos,core)
        assert poly.is_valid and abs(poly.area-cellarea)<max(1e-3,.001*cellarea)
        pieces.append(poly)
        parts.append(dict(suffix=suffix,common=int(mask.sum()),without_range_support=nzero,support_all_measured_windows=nfull,
                 range_origin_s=rule["physical_range_origin_s"],matched_instrument=rule["instrument_model"],
                 shape=list(mask.shape),search_core=int(core.sum()),core_area_km2=poly.area/1e6))
    whole=unary_union(pieces) if pieces else Polygon()
    assert whole.is_valid
    (CACHE/f"domain_{g}.wkb").write_bytes(whole.wkb)
    if g==3:
        origin=read(HERE.parent/"finnish_independent_sea/grid_3.json")
        assert abs(origin["group_area_km2"]-whole.area/1.e6)<1.e-9 and sum(q["search_core"] for q in parts)==origin["searched_cells"]
    result=dict(group=g,platform="S1B",polarization="VV",swath=spec["swath"],epsg=3035,pixel_step=12,center_subpoints=4,
            actual_measured_windows=len(values),used_references=False,parts=parts,excluded_grd_slices=excluded,
            recipes=recipes,group_area_km2=whole.area/1e6,common_finite_cells=sum(a["common"] for a in parts),
            searched_cells=sum(a["search_core"] for a in parts),nominal_water_km2=spec["nominal_finnish_water_km2"])
    write(HERE/f"grid_{g}.json",result)
    print("ground ready",g,result["searched_cells"],round(result["group_area_km2"],3),flush=True)


def run(g):
    existing=HERE/f"grid_{g}.json"
    if existing.exists():
        q=read(existing)
        assert all((CACHE/str(g)/("sea_"+p["suffix"]+".npz")).is_file() for p in q["parts"])
        return
    acquire(g)
    compute(g)


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("groups",nargs="+",type=int)
    for g in cli.parse_args().groups:run(g)
