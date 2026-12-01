"""Independent workbook and buffered-water cross-check with a positive grid-mask control."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
from openpyxl import load_workbook
from audit import Record,read,domain,overlap


def main(project,data,cache,results,out):
    sys.path.insert(0,str(project/"denmark_sar_teacher/private/geodeps"))
    from shapely.geometry import Point
    from shapely.prepared import prep
    from pyproj import Transformer
    workbook_points={}
    for k in ["2017v1","2019v1","2019v2","2021v1"]:
        f=load_workbook(cache/(k+".xlsx"),read_only=True,data_only=True)
        workbook_points[k]=[(float(r[5]),float(r[4])) for r in f.active.values
                             if isinstance(r[5],(float,int)) and isinstance(r[4],(float,int))
                             and -180 <= r[5] <= 180 and -90 <= r[4] <= 90]
        f.close()
    subjects={}
    for key in ["gt_2016Q3-2021Q1_nsb","gt_2019Q4_nsb","gt_2021Q2_nsb"]:
        # Independent of centroid. Any portion of an authored 100 m polygon may intersect.
        subjects[key]=read(cache/(key+".geojson"))["features"]
    from shapely.geometry import shape
    from shapely.ops import transform
    by_day={}
    for day in ["20200824","20200910"]:
        dom=domain(project,data/"dense_later_replay"/day,day)
        sea,forward,west,north,cells,manifest=dom
        buf=prep(sea.buffer(250))
        ccounts={k:sum(buf.covers(Point(*forward.transform(x,y))) for x,y in points)
                 for k,points in workbook_points.items()}
        to_geo=Transformer.from_crs(32631,4326,always_xy=True)
        outline=prep(transform(to_geo.transform,sea.buffer(250)))
        crosses={k:sum(outline.intersects(shape(f["geometry"])) for f in features)
                 for k,features in subjects.items()}
        # The first eligible cell is chosen only from the published domain, independent of chart values.
        j=int(np.flatnonzero(cells)[0]);r,c=np.unravel_index(j,cells.shape)
        x,y=west+(c+.5)*20,north-(r+.5)*20
        control=overlap([Record((),to_geo.transform(x,y),"","")],dom)
        assert control["valid_cell"]==1 and control["within_200m_of_valid_center"]==1
        assert not any(ccounts.values()) and not any(crosses.values())
        assert results["dates"][day]["valid_cells"]==int(cells.sum())
        by_day[day]=dict(geographic_workbook_point_hits_in_250m_buffer=ccounts,
                         any_part_of_original_manual_polygon_overlaps_250m_buffer=crosses,
                         synthetic_valid_cell_center_control=control)
    out.write_text(json.dumps(dict(workbook_numeric_coordinate_pairs={k:len(p) for k,p in workbook_points.items()},
                                   dates=by_day),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ["project","data","cache","results","out"]:
        p.add_argument("--"+k,type=Path,required=True)
    args=vars(p.parse_args())
    args["results"]=read(args["results"])
    main(**args)
