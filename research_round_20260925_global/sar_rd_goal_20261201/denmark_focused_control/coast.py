"""Partition the already merged focused-GRD alerts using independent shoreline maps."""
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import shapely
from shapely.geometry import box
from shapely.ops import transform

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"tools_local"))
from make_searchable_sea import gshhg_layer,TO_DEGREES
from offset import calls_after_merge, read, water_mask, xyz_rows
from reference import Grid


def run():
    grid=Grid(HERE/"private/annotation.xml")
    corners=np.array([[0,0],[grid.h-1,0],[0,grid.w-1],[grid.h-1,grid.w-1]])
    corners=grid.forward(corners)[:,:2]
    bounds=(*corners.min(axis=0)-.15,*corners.max(axis=0)+.15)
    ne=water_mask(bounds).context
    with ZipFile(ROOT/"engineering_local/gshhg-shp-2.3.7.zip") as arc:
        fine=transform(TO_DEGREES,gshhg_layer(arc,"f",1,box(*bounds)))
    for mask in (ne,fine):
        shapely.prepare(mask)
    refs=np.array([p for _,p in read(HERE/"private/anonymous_30.json")])
    records=read(HERE/"private/calls.json")
    primary=read(HERE/"result.json")["30"]

    def classify(ll):
        if ((ll.min(0)<bounds[:2])|(ll.max(0)>bounds[2:])).any():
            raise ValueError("Point beyond extracted shoreline domain")
        pts=shapely.points(ll)
        a,b=~shapely.covers(ne,pts),~shapely.covers(fine,pts)
        return dict(both_ocean=int((a&b).sum()),both_mapped_inland=int((~a&~b).sum()),
                    only_natural_earth_water=int((a&~b).sum()),only_gshhg_ocean=int((~a&b).sum()))

    out={}
    for name,cut in read(HERE/"scan.json")["cuts"].items():
        tree,replay=calls_after_merge(records,grid,cut,primary[name])
        x,y,z=tree.data.T
        ll=np.rad2deg(np.stack((np.arctan2(y,x),np.arctan2(z,np.hypot(x,y))),axis=1))
        if not np.allclose(xyz_rows(ll),tree.data,rtol=0,atol=2e-8):
            raise ValueError("Ground-coordinate round trip failed")
        classes=classify(ll)
        if sum(classes.values())!=replay["retained"]:
            raise ValueError("Strata do not partition the frozen alerts")
        out[name]=dict(retained_alerts=replay["retained"],shoreline_categories=classes)
    report=dict(source="full focused GRD slice; post hoc centre stratification only",coastlines=["Natural Earth 1:10m","GSHHG 2.3.7 full level 1"],
        reference_30s_locations=classify(refs),thresholds=out,verified_negative_area=None,operational_false_alert_density=None)
    (HERE/"coast.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
