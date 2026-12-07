"""Screen official acquisition planning for publicly observed Rostock coastal waters."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import math
from pathlib import Path
import runpy
from xml.etree import ElementTree as ET

from shapely.geometry import Point, Polygon

HERE=Path(__file__).resolve().parent
BASE=runpy.run_path(str(HERE.parent/"saltstraumen_live_native_prospective"/"probe.py"))
REFERENCE=(12.095,54.175)
FIRST="2026-12-08"
LAST="2026-12-17"


def solar(when,point):
    d=datetime.fromisoformat(when.replace("Z","+00:00"))
    mins=d.hour*60+d.minute+d.second/60
    k=2*math.pi*(d.timetuple().tm_yday-1+(mins/60-12)/24)/365
    et=229.18*(.000075+.001868*math.cos(k)-.032077*math.sin(k)-.014615*math.cos(2*k)-.040849*math.sin(2*k))
    decl=.006918-.399912*math.cos(k)+.070257*math.sin(k)-.006758*math.cos(2*k)+.000907*math.sin(2*k)-.002697*math.cos(3*k)+.00148*math.sin(3*k)
    h=math.radians((mins+et+4*point[0])/4-180)
    lat=math.radians(point[1])
    return round(math.degrees(math.asin(math.sin(lat)*math.sin(decl)+math.cos(lat)*math.cos(decl)*math.cos(h))),2)


def parse(name):
    b,r=BASE["fetch"](BASE["PLAN"]+name,5_000_000)
    node=ET.fromstring(b)
    matches=[]
    for item in node.findall(".//{*}Placemark"):
        k={elt.attrib["name"]:elt.findtext("{*}value") for elt in item.findall("./{*}ExtendedData/{*}Data")}
        if k.get("Mode")!="IW" or not FIRST<=k["ObservationTimeStart"]<LAST:
            continue
        polygons=[Polygon([tuple(map(float,t.split(",")[:2])) for t in x.text.split()])
                  for x in item.findall(".//{*}coordinates")]
        if not any(p.is_valid and p.covers(Point(REFERENCE)) for p in polygons):
            continue
        bounds=[k["ObservationTimeStart"]+"Z",k["ObservationTimeStop"]+"Z"]
        matches.append({"platform":k["SatelliteId"],"take":k["DatatakeId"].zfill(6),"plan_bounds_utc":bounds,
                        "sun_geometry_endpoints_deg":[solar(t,REFERENCE) for t in bounds]})
    return {"official_source":r,"nominal_plan_scope_matches":matches}


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    with ThreadPoolExecutor(2) as pool:
        results=list(pool.map(parse,BASE["PLANS"]))
    status={"fixed_public_entrance_reference":REFERENCE,"plan_days_start_inclusive_end_exclusive":[FIRST,LAST],
            "results":results,"verified_synchronous_frames":0,"formal_independent_water_km2":0,
            "mode":"Geometric times and solar approximations only"}
    with args.output.open("x",encoding="utf8",newline="\n") as file:
        file.write(json.dumps(status,indent=2,sort_keys=True)+"\n")
    print(json.dumps([r["nominal_plan_scope_matches"] for r in results]))
