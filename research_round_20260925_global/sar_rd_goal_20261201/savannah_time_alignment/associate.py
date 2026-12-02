"""Read all four sealed alert sets before comparing the historical observation."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import Geod
import shapely

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
DATA=BASE/HERE.name
sys.path.insert(0,str(HERE.parent/"savannah_repeat_search"))
import score as historical
old=historical.previous
GATES=(20,50,120)
LABELS=("scene_centre","earlier","time_aligned","later")


def main():
    meta=json.loads((HERE.parent/"independent_us_port_reference/radar_supplement.json").read_bytes())
    epoch=datetime.fromisoformat(meta["start_utc"].replace("Z","+00:00")).timestamp()
    whole=epoch+np.array(meta["tx_first_last_s"])
    lock=json.loads((HERE/"lock.json").read_bytes())
    clocks=json.loads((HERE/"timing.json").read_bytes())
    for lab in LABELS:
        receipt=json.loads((DATA/lab/"candidate_lock.json").read_bytes())
        assert receipt["positions_sha256"]==sha256((DATA/lab/"water_blind.npz").read_bytes()).hexdigest()==lock["windows"][lab]["positions_sha256"]
    with np.load(BASE/"savannah_repeat_search/plane_cache.npz") as z:
        plane=(z["xyz"],z["basis"],float(z["spacing"]))
    old.HERE=DATA;old.DATA=DATA
    fields={}
    for lab in LABELS:
        old.LOCKS={17:(lab,f"{lab}/candidate_lock.json",lock["windows"][lab]["positions_sha256"])}
        _,domain,fields[lab],_,area=old.mesh(17,32617,plane)
    out={};geod=Geod(ellps="WGS84")
    for lab in LABELS:
        t=np.array([datetime.fromisoformat(x).timestamp() for x in clocks["windows"][lab]["first_mid_last_utc"]])
        rows,_,_=historical.local_references(t,whole)
        per_rule={}
        for rule,items in rows.items():
            positions=np.array([p for p,wet in items]).reshape(-1,2)
            projected=old.project(positions,4326,32617) if len(positions) else positions
            admitted=shapely.intersects_xy(domain,*projected.T)
            positions=positions[admitted]
            count=len(positions)
            hits={}
            nearest={}
            for arm,arr in fields[lab].items():
                xy=old.project(arr,32617,4326) if len(arr) else arr
                d=np.empty((count,len(xy)))
                if d.size:
                    for i,pt in enumerate(positions):
                        d[i]=geod.inv(np.repeat(pt[0],len(xy)),np.repeat(pt[1],len(xy)),xy[:,0],xy[:,1])[2]
                hits[arm]=[old.counts(d,g)["matched"] for g in GATES]
                if rule=="direct_whole_aperture" and arm.endswith("__cap20"):
                    assert count==1
                    nearest[arm]=float(np.min(d)) if d.size else None
            per_rule[rule]=dict(common_nominal=len(items),searchable=count,hits_at_20_50_120m=hits)
            if nearest:
                per_rule[rule]["closest_of_20_m_from_fixed_direct_report"]=nearest
        out[lab]=per_rule
    first_result=json.loads((HERE.parent/"savannah_repeat_search/results.json").read_bytes())
    if lock["entire_old_alarm_table_reproduced"]:
        for rule,data in out["earlier"].items():
            assert data["searchable"]==first_result["reference"][rule]["scoreable"]
            for arm,hits in data["hits_at_20_50_120m"].items():
                assert hits==[first_result["one_to_one_anonymous_hits"][rule][arm][str(g)] for g in GATES]
    summary=dict(common_scoreable_cells=lock["common_scoreable"],
                 geodesic_area_km2=area["independent_sum_wgs84_geodesic_cells_km2"],unchanged_old_search=lock["entire_old_alarm_table_reproduced"],
                 range_gates_m=GATES,query_uses_recorded_whole_second_only=True,windows=out,
                 single_historical_direct_report=True,true_population_precision=None,true_fa_density=None)
    (HERE/"results.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()

