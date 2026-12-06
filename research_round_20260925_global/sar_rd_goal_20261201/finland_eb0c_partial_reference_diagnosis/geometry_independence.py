"""Compute independent metric geometry without opening waveform objects."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch


HERE=Path(__file__).resolve().parent


def run(data):
    base=runpy.run_path(str(HERE/"study.py"))
    part=runpy.run_path(str(base["PART"]/"study.py"))
    fi=runpy.run_path(str(part["OLD"]))
    sys.path.insert(0,str(fi["FIN"]))
    static=runpy.run_path(str(fi["FIN"]/"partial_static_rd.py"))
    april=runpy.run_path(str(fi["APRIL"]))
    _,_,_,_,_,gate,transfer,nor,dan=april["modules"]()
    src,geo=dan["src"],dan["geo"]
    src.EPOCH=fi["EPOCH"]
    src.GPS_AT_EPOCH=(src.EPOCH-datetime(1980,1,6,tzinfo=timezone.utc)).total_seconds()+18
    original=src.read
    lock=base["read"](base["PART"]/"prelock.json")
    receipt=base["read"](HERE/"blind_replay.json")
    assert receipt["original_plan_sha256"]==base["sha"](base["PART"]/"prelock.json")
    assert receipt["original_blind_sha256"]==base["sha"](base["PART"]/"blind.json")
    with patch.object(src,"read",lambda *a,**k:april["retry"](original,*a,**k)):
        prod,_=part["inputs"](data,fi,src,geo,static["orbital"])
        native,_=part["headers"](fi,src,prod)
        _,_,broad,_,summary=part["plan"](data,fi,src,geo,prod,native,nor,gate,transfer)
    for name in ("geo_strict_sha256","geo_measured_sha256","budget_plan_sha256","planned_echo_bytes",
                 "planned_objects","official_geom_sha256","objects_per_window"):
        assert json.loads(json.dumps(summary[name]))==lock[name]
    s,cell,position,*_=base["unique_reference"](data,fi,src,geo,broad,native)[0]
    ll=geo.inverse(cell[0]*250+125,cell[1]*250+125)
    center=fi["GRID_LOCAL"].transform(cell[0]*250+125,cell[1]*250+125)
    reported=fi["WGS_LOCAL"].transform(*position)
    geod=fi["EARTH"]
    corner=geo.inverse(cell[0]*250,cell[1]*250)
    lonp=geo.inverse((cell[0]+1)*250,cell[1]*250)
    latp=geo.inverse(cell[0]*250,(cell[1]+1)*250)
    d=geod.inv(*ll,*position)[2]
    print(json.dumps(dict(own_utm_distance=((center[0]-reported[0])**2+(center[1]-reported[1])**2)**.5,
        own_geod_distance=d, cell_width_m=geod.inv(*corner,*lonp)[2],
        cell_height_m=geod.inv(*corner,*latp)[2],waveform_bytes=0),sort_keys=True),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("data_root",type=Path)
    run(p.parse_args().data_root)
