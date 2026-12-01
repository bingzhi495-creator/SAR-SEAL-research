"""Keep geometric inputs and independently observed GRD labels in separate ordinary local files."""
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
sys.path.insert(0,str(HERE.parent/"static_land_transfer"))
from transfer import centres,select_rule
from acquire import PRIVATE,save
from range_support import GEO,prescription
from static_profiles import shapefile


def main(group,step,coast_path):
    feature=json.loads(GEO.read_text())["features"][group]
    polygon=shape(feature["geometry"])
    prepare(polygon)
    area=polygon.envelope.buffer(.03)
    with shapefile.Reader(str(coast_path)) as reader:
        coast=unary_union([shape(s.__geo_interface__).intersection(area) for s in reader.iterShapes() if box(*s.bbox).intersects(area)])
    prepare(coast)
    parts=[]
    for path in sorted(PRIVATE.glob("S1A_IW_GRDH_*.xml")):
        inputs=centres(path,polygon,coast,step)
        if inputs is None:
            continue
        valid,xyz,ref,cols=inputs
        if not valid.any():
            continue
        xml=ET.parse(path)
        if group==1:
            rule=prescription(1,xml)
        else:
            packets=json.loads((HERE.parent/"static_land_transfer"/"private"/"timing.json").read_text())
            rule=select_rule(xml,packets)
        suffix=f"{group}_{step}_{path.stem[-4:]}"
        np.savez(LOCAL/f"grid_{suffix}.npz",xyz=xyz,mask=valid,cols=cols)
        # Store real GRD values solely as reference data for the scoring process.
        ref[~valid]=np.nan
        np.save(LOCAL/f"reference_{suffix}.npy",ref)
        save(LOCAL/f"grid_timing_{suffix}.json",dict(fs=rule["fs"],physical_range_origin_s=rule["origins"]["physical_nominal"],
             carrier_hz=float(xml.findtext(".//radarFrequency"))))
        parts.append(dict(suffix=suffix,land_cells=int(valid.sum())))
    assert len(parts)==(1 if group==1 else 2)
    save(HERE/f"coverage_{group}_{step*10}.json",dict(group=group,step_m_approx=step*10,parts=parts))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",type=int,choices=[1,4])
    p.add_argument("step_pixels",type=int,choices=[32,12])
    p.add_argument("natural_earth",type=Path)
    a=p.parse_args()
    main(a.group,a.step_pixels,a.natural_earth)
