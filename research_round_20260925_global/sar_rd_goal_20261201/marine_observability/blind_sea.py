"""Materialize complete fixed-sea power and GRD response grids before loading any vessel report."""
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from shapely import prepare
from shapely.geometry import box,shape
from shapely.ops import unary_union

HERE=Path(__file__).resolve().parent
LOCAL=HERE/"private"
LOCAL.mkdir(exist_ok=True)
sys.path.insert(0,str(HERE.parent/"static_land_transfer"))
from transfer import centres,select_rule
from acquire import PRIVATE,save
from range_support import GEO,prescription
from static_profiles import shapefile
sys.path.insert(0,str(HERE.parent/"rd_power_land"))
from project import project
from pyproj import Transformer


def main(group,step,coast_path):
    source=HERE.parent/"rd_power_land"/"private"
    power=np.load(source/f"power_{group}.npy",mmap_mode="r",allow_pickle=False)
    clock=json.loads((source/f"power_clock_{group}.json").read_text())
    poly=shape(json.loads(GEO.read_text())["features"][group]["geometry"])
    area=poly.envelope.buffer(.03)
    with shapefile.Reader(str(coast_path)) as reader:
        land=unary_union([shape(s.__geo_interface__).intersection(area) for s in reader.iterShapes() if box(*s.bbox).intersects(area)])
    sea=area.difference(land)
    prepare(poly)
    prepare(sea)
    to_local=Transformer.from_crs(4978,32633,always_xy=True)
    parts=[]
    for path in sorted(PRIVATE.glob("S1A_IW_GRDH_*.xml")):
        data=centres(path,poly,sea,step)
        if data is None:
            continue
        valid,xyz,ref,_=data
        if not valid.any():
            continue
        xml=ET.parse(path)
        if group==1:
            rule=prescription(1,xml)
        else:
            packets=json.loads((HERE.parent/"static_land_transfer"/"private"/"timing.json").read_text())
            rule=select_rule(xml,packets)
        geometry=dict(fs=rule["fs"],physical_range_origin_s=rule["origins"]["physical_nominal"],
                      carrier_hz=float(xml.findtext(".//radarFrequency")))
        projected=project(power,{"xyz":xyz},clock,geometry)[0]
        pwr=np.full(valid.shape,np.nan)
        pwr[valid]=projected
        ref[~valid]=np.nan
        centre=xyz.mean(axis=0)
        xy=np.stack(to_local.transform(centre[:,0],centre[:,1],centre[:,2])[:2],axis=1)
        suffix=f"{group}_{step}_{path.stem[-4:]}"
        np.savez(LOCAL/f"sea_{suffix}.npz",xy=xy,reference=ref,power=pwr,mask=valid)
        parts.append(dict(suffix=suffix,eligible_ocean_grid_cells=int(valid.sum())))
    save(HERE/f"blind_{group}_{step*10}.json",dict(group=group,grid_spacing_m_approx=step*10,parts=parts,
         geometry="same calibrated range and signed-Doppler prescription as static land",used_ais=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",type=int,choices=[1,4])
    p.add_argument("step",type=int,choices=[12,32])
    p.add_argument("coast",type=Path)
    a=p.parse_args()
    main(a.group,a.step,a.coast)
