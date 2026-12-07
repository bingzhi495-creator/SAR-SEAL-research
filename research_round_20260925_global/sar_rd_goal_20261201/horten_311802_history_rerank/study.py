"""Compare the locked native RD ordering with past same-location radar contrast."""

from argparse import ArgumentParser
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DENSE=ROOT/"horten_311802_dense_blind_grid"
D=runpy.run_path(str(DENSE/"study.py"))
S=D["S"]
A=D["A"]
C=runpy.run_path(str(ROOT/"horten_311802_chart_alarm_join"/"study.py"))
G=runpy.run_path(str(DENSE/"geometry.py"))
NAMES=("reference_none","same_location","east_400m","west_400m")
PENALTY=3.0
PERCENTILE=.9


def fixed(cells, data, mask):
    rows=[(row,pair) for row,pair,valid in zip(cells,data,mask,strict=True) if valid]
    prior=[(row,contrast) for row,(contrast,side) in rows]
    broad=S["suppress"]([(row,contrast) for row,(contrast,side) in rows if contrast>0])
    strict=S["suppress"]([(row,contrast) for row,(contrast,side) in rows if contrast>0 and side>=8])
    point=S["suppress"](prior)
    return {"six":broad,"six_8db":strict,"top_9":point[:9],"top_13":point[:13]}


def new_scores(values, mask, history, period_count):
    answer={}
    summary={}
    joint=np.isfinite(history).all(axis=1)
    if not period_count or not joint.any():
        return answer,summary,joint
    if period_count!=2:
        names=("single_exploratory",)
    else:
        names=NAMES
    thresholds=np.quantile(history[joint],PERCENTILE,axis=0)
    applied=history>=thresholds[None,:]
    applied&=joint[:,None]
    base=np.asarray(values)
    for i,name in enumerate(NAMES):
        if name not in names:
            continue
        adjust=np.zeros(len(base)) if i==0 else PENALTY*applied[:,i-1]
        shifted=np.column_stack((base[:,0]-adjust,base[:,1]))
        answer[name]=shifted
        summary[name]={"threshold":float(thresholds[i-1]) if i else None,
                       "penalized_cells_in_selected_scope":int((adjust[mask]>0).sum()),
                       "penalized_all_common_cells":int((adjust>0).sum())}
    if names==("single_exploratory",):
        answer["single_exploratory"]=np.column_stack((base[:,0]-PENALTY*applied[:,0],base[:,1]))
        summary["single_exploratory"]={"threshold":float(thresholds[0]),
                                   "penalized_cells_in_selected_scope":int(applied[mask,0].sum()),
                                   "penalized_all_common_cells":int(applied[:,0].sum())}
    return answer,summary,joint


def inside(cells, refs):
    return [(e,n) for e,n in refs if any(max(abs(e-row.easting_m),abs(n-row.northing_m))<=50 for row in cells)]


def fingerprints(detected):
    choices={origin:{arm:{scope:{branch:{gate:[row.grid_id for row in g] for gate,g in gates.items()}
                      for branch,gates in arms.items()} for scope,arms in scopes.items()}
                      for arm,scopes in slots.items()} for origin,slots in detected.items()}
    return sha256(json.dumps(choices,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def matches(all_sets, positions):
    return {o:{a:{scope:{variant:{g:A["match"](rows,positions[scope]) for g,rows in gates.items()}
                            for variant,gates in arms.items()} for scope,arms in scopes.items()}
               for a,scopes in slots.items()} for o,slots in all_sets.items()}


def driver():
    provider=runpy.run_path(str(ROOT/"horten_311802_historical_grd_access"/"provider.py"))
    returned=[]
    def compare(blind,cells,scores):
        C["verify_blind"](blind)
        histories,source=provider["measure"](cells)
        array=np.asarray(histories,dtype=float)
        if array.shape!=(len(cells),3):
            raise ValueError("History measurement differs from the registered three fixed offsets")
        common=np.isfinite(array).all(axis=1)
        archive_periods=source["history_count"]
        if archive_periods==2 and not common.any():
            raise ValueError("Provider reported two histories without shared water support")
        masks={"same_support":common,"full_and_missing_fallback":np.ones(len(cells),dtype=bool)}
        selected,settings={},{}
        for origin,windows in scores.items():
            settings[origin]={}
            selected[origin]={}
            for arm, values in windows.items():
                selected[origin][arm]={}
                settings[origin][arm]={}
                for domain,mask in masks.items():
                    shifted,notes,check=new_scores(values,mask,array,archive_periods)
                    if not np.array_equal(common,check):
                        raise ValueError("Different physical sides were allowed to influence branch eligibility")
                    shifted.setdefault("reference_none", values)
                    settings[origin][arm][domain]=notes
                    selected[origin][arm][domain]={name:fixed(cells,head,mask) for name,head in shifted.items()}
        stamp=fingerprints(selected)
        print(json.dumps({"preregistered_candidate_fingerprint":stamp,"history_common_valid":int(common.sum()),
                          "complete_historical_acquisitions":archive_periods}),flush=True)
        beam,_,_=S["M"]["verified_receipts"]()
        left,right=map(datetime.fromisoformat,beam["packet_clock"]["packet_group_bounds_utc"])
        clock=left+(right-left)/2
        all_positions=[]
        def visit(resolve):
            all_positions.append(A["D"].transform(*resolve(clock)))
        ref=S["P"]["REFERENCES"]["apply_to_311802"](visit)
        positions={name:inside([r for r,take in zip(cells,mask,strict=True) if take],all_positions)
                   for name,mask in masks.items()}
        result={"reference_receipt":ref,"locked_blank_map_order_sha256":stamp,
                "scene_history_receipt":source,"current_scientific_reading":blind["science"],
                "all_eligible_grid_centres":len(cells),"original_history_available":int(np.isfinite(array[:,0]).sum()),
                "three_positions_common_history_available":int(common.sum()),
                "three_positions_common_wet_km2":sum(float(row.water_overlap_m2) for row,used in zip(cells,common,strict=True) if used)/1e6,
                "reference_positions_in_scope":{k:len(v) for k,v in positions.items()},
                "calibration":settings,"frozen_diagnostics":matches(selected,positions),
                "formal_independently_scoreable_water_km2":0,"saved_radar_or_picture_positions":0,
                "protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()}
        returned.append(result)
    S["run"](grid_provider=G["apply_to_grid"],candidate_consumer=compare)
    out,=returned
    return out


if __name__=="__main__":
    arg=ArgumentParser(description=__doc__)
    arg.add_argument("--output",type=Path,default=HERE/"results.json")
    args=arg.parse_args()
    body=(json.dumps(driver(),indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    args.output.write_bytes(body)
    print(sha256(body).hexdigest())
