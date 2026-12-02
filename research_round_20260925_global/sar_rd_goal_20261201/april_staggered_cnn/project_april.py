"""Recover the four measured subpoints that made each archived April RD cell."""
import argparse
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy import ndimage
from shapely import prepare
from shapely.geometry import box,shape
from shapely.ops import unary_union

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"candidate_suppression_scale"))
import external as ex
sys.path.insert(0,str(ex.PROJECT/"tools_local"))
sys.path.insert(0,str(ex.PROJECT/"static_land_transfer"))
from transfer import centres
from range_support import prescription,GEO
from acquire import PRIVATE
from static_profiles import shapefile
from validate_grid import precise_orbit
from pyproj import Transformer
sys.path.insert(0,str(HERE.parent/"norway_aperture_compare"))
from projector import geometry,sample_rows

DAY="20240403"
CACHE=ex.DATA/HERE.name
ORIGINAL=ex.PROJECT/"denmark_iw3_repeat/private"
PROJ=Transformer.from_crs(4978,32633,always_xy=True)


def all_cells(_url,rows,cols):
    # Previously measured GRD and range-support masks are loaded from the actual historical sea grid below.
    # Ask the unchanged geolocation routine only for the geometric superset of the approved cells.
    return np.ones((len(rows),len(cols)),dtype=np.uint8)


def measured(points,power,clock,params,orbit):
    q=points.reshape(-1,3)
    t=np.array(clock["centres_s"])
    out=np.empty(len(q))
    count=np.empty(len(q),dtype=np.uint8)
    for k in range(0,len(q),768):
        cut=slice(k,k+768)
        tau,doppler=geometry(q[cut],t,clock["rank_swst_s"],orbit,params["carrier_hz"])
        col=(tau-params["origin_s"])*params["fs"]
        ok=(col>=0)&(col<power.shape[-1]-1)
        out[cut]=sample_rows(power,doppler,col,ok,clock["pri_s"])
        count[cut]=ok.sum(1)
    return out.reshape(points.shape[:2]),count.reshape(points.shape[:2])


def run(group):
    temp=CACHE/"scratch"
    temp.mkdir(parents=True,exist_ok=True)
    tempfile.tempdir=str(temp)
    meta,_=ex.domain(DAY)
    assert group in meta["groups"] and not meta["uses_broadcast"]
    src=ORIGINAL/str(group)
    power=np.load(src/f"power_{group}.npy",mmap_mode="r",allow_pickle=False)
    clock=ex.read(src/f"power_clock_{group}.json")
    packets=ex.read(src/"timing.json")
    assert power.shape==(85,64,17218) and np.issubdtype(power.dtype,np.floating)
    assert len(clock["centres_s"])==85 and len(packets)==1410
    feat=ex.read(GEO)["features"][group]
    assert feat["properties"]["swath"]=="IW3" and feat["properties"]["raw_start"].startswith("2024-04-03")
    footprint=shape(feat["geometry"])
    bounds=footprint.envelope.buffer(.03)
    with shapefile.Reader(str(ex.PROJECT/"geometry_local/ne_10m_land.zip")) as reader:
        land=unary_union([shape(x.__geo_interface__).intersection(bounds) for x in reader.iterShapes()
                          if bounds.intersects(box(*x.bbox))])
    sea=bounds.difference(land)
    prepare(sea)
    prepare(footprint)
    orbit=precise_orbit()
    entry=next(e for g,e in zip(meta["groups"],meta["parts"]) if g==group)
    work=CACHE/str(group)
    work.mkdir(parents=True,exist_ok=True)
    details=[]
    for info in entry["parts"]:
        suffix=info["part"]
        path,=PRIVATE.glob(f"S1A_IW_GRDH_*{suffix}.xml")
        geo_mask,xyz,_,_=centres(path,footprint,sea,12,intensity_reader=all_cells)
        with np.load(src/f"sea_{group}_12_{suffix}.npz",allow_pickle=False) as ar:
            mask,old,focused,oldxy=(ar[k] for k in ("mask","power","reference","xy"))
        assert np.all(~mask|geo_mask) and np.all(focused[mask]>0)
        xyz=xyz[:,mask[geo_mask]]
        xml=ET.parse(path)
        rule=prescription(group,xml,packets)
        assert rule["n"]==power.shape[-1]
        params=dict(fs=rule["fs"],origin_s=rule["origins"]["physical_nominal"],carrier_hz=float(xml.findtext(".//radarFrequency")))
        field,support=measured(xyz,power,clock,params,orbit)
        xy=np.column_stack(PROJ.transform(*xyz.mean(axis=0).T)[:2])
        maxdist=float(np.max(np.linalg.norm(xy-oldxy,axis=1)))
        error=float(np.max(np.abs(field.mean(axis=0)/old[mask]-1)))
        assert maxdist<2e-7 and error<1e-11 and support.min()>0 and np.all(field>0)
        H,W=mask.shape
        fine=np.full((2*H,2*W),np.nan)
        vectors=np.full((2*H,2*W,3),np.nan)
        for k,(i,j) in enumerate(((0,0),(0,1),(1,0),(1,1))):
            fine[i::2,j::2][mask]=field[k]
            vectors[i::2,j::2][mask]=xyz[k]
        # Keep exactly the original subpoint summation order in the unshifted phase.
        whole=np.add.reduce((fine[:-1,:-1],fine[:-1,1:],fine[1:,:-1],fine[1:,1:]))/4
        m=np.add.reduce((vectors[:-1,:-1],vectors[:-1,1:],vectors[1:,:-1],vectors[1:,1:]))/4
        loc=np.stack(PROJ.transform(*m.transpose(2,0,1))[:2],axis=-1)
        coarse=ndimage.binary_erosion(mask,np.ones((3,3)))&(ex.ring_sum(mask.astype(np.int32))>=100)
        assert coarse.sum()==info["searched_cells"]
        boundary=coarse.repeat(2,axis=0).repeat(2,axis=1)
        eligible=boundary[:-1,:-1]&boundary[1:,:-1]&boundary[:-1,1:]&boundary[1:,1:]
        assert np.array_equal(eligible[::2,::2],coarse)
        np.savez_compressed(work/f"means_{suffix}.npz",power=whole,valid=np.isfinite(whole),eligible=eligible,xy=loc)
        details.append(dict(original_valid=int(mask.sum()),original_core=int(coarse.sum()),
                            max_relative_power_error=error,max_center_error_m=maxdist,
                            subpoint_effective_time_windows=[int(support.min()),int(support.max())]))
    ex.save(work/"status.json",dict(group=group,parts=details))
    print(group,len(details),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("groups",nargs="+",type=int)
    for g in parser.parse_args().groups:
        run(g)
