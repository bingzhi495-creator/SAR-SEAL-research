"""Join fixed blind water alarms to mapped civilian chart features."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from shapely.geometry import Point
from shapely.ops import unary_union

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DENSE=ROOT/"horten_311802_dense_blind_grid"
S=runpy.run_path(str(ROOT/"horten_311802_blind_water_rd"/"study.py"))
R=runpy.run_path(str(DENSE/"study.py"))
B=runpy.run_path(str(ROOT/"horten_311802_fixed_chart_audit"/"probe.py"))
G=runpy.run_path(str(DENSE/"geometry.py"))
PLAY=2000


def verify_blind(new):
    old=json.loads((DENSE/"results.json").read_bytes())["dense_blind_receipt"]
    actual=deepcopy(new)
    actual_cmr=actual["geometry"]["data"]["cmr"]
    old_cmr=old["geometry"]["data"]["cmr"]
    for observed, reference in zip(actual_cmr,old_cmr,strict=True):
        for k in ("bytes","sha256"):
            observed[k]=reference[k]
    if actual!=old:
        raise ValueError("Original blind results did not close before chart association")


def catalogue(cells, context, features):
    pts=[Point(row.easting_m,row.northing_m) for row in cells]
    boundary=context["geometry"].boundary
    distances=np.array([boundary.distance(pt) for pt in pts])
    strata=np.digitize(distances,[50,200,500])+4*np.array([row.is_full_water_cell for row in cells],dtype=int)
    all_distances=[]
    cats=B["CATEGORIES"]
    for cat in cats:
        scope=unary_union([obj.geometry for obj in features if obj.category==cat])
        all_distances.append([pt.distance(scope) if not scope.is_empty else np.inf for pt in pts])
    matrix=np.asarray(all_distances).T[:,:,None]<=np.asarray(B["RADII"])[None,None,:]
    return strata,matrix


def samples(strata, indices, repetition):
    rng=np.random.default_rng(311802)
    group=[(pool,int((strata[indices]==k).sum())) for k in np.unique(strata)
             for pool in [np.flatnonzero(strata==k)] if np.any(strata[indices]==k)]
    picks=np.column_stack([[rng.choice(pool,size=qty,replace=False) for _ in range(repetition)]
                           for pool,qty in group]) if group else np.zeros((repetition,0),dtype=int)
    coverage=[{"stratum":int(k),"grid_centres":int((strata==k).sum()),
               "alarm_centres":int((strata[indices]==k).sum())} for k in np.unique(strata)]
    return picks,coverage


def summarize(matrix, strata, picked):
    observed=matrix[picked].sum(axis=0)
    sites,strata_counts=samples(strata,picked,PLAY)
    expectation=np.zeros(matrix.shape[1:])
    for group in strata_counts:
        use=strata==group["stratum"]
        expectation+=matrix[use].mean(axis=0)*group["alarm_centres"]
    replicates=matrix[sites].sum(axis=1)
    low,median,high=np.quantile(replicates,[.05,.5,.95],axis=0)
    joined={}
    for i,k in enumerate(B["CATEGORIES"]):
        joined[k]={str(radius):{"count":int(observed[i,j]),"all_grid_near":int(matrix[:,i,j].sum()),
                                "matched_strata_expected":float(expectation[i,j]),
                                "matched_grid_count_quantiles_05_50_95":[float(low[i,j]),float(median[i,j]),float(high[i,j])]}
                   for j,radius in enumerate(B["RADII"])}
    return {"candidate_centres":len(picked),"coastal_complete_wet_strata":strata_counts,"count_near_category":joined}


def run():
    captured=[]
    def compare(locked,cells,score):
        verify_blind(locked)
        coarse=[i for i,row in enumerate(cells) if row.easting_m%200==0 and row.northing_m%200==0]
        subset=[cells[i] for i in coarse]
        coarse_scores={key:{arm:[values[i] for i in coarse] for arm,values in series.items()} for key,series in score.items()}
        sets={100:R["selections"](cells,score),200:R["selections"](subset,coarse_scores)}
        keys={k:{o:{arm:{cut:[row.grid_id for row in g] for cut,g in cuts.items()} for arm,cuts in arms.items()}
                 for o,arms in v.items()} for k,v in sets.items()}
        commitment=sha256(json.dumps(keys,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        dense_registered=json.loads((DENSE/"results.json").read_bytes())
        if commitment!=dense_registered["locked_before_references_candidate_order_sha256"]:
            raise ValueError("Original 100 m and 200 m blind ordering did not reproduce")
        print(commitment,flush=True)
        grid_index={row.grid_id:i for i,row in enumerate(cells)}
        merged={}
        def visit(features,context):
            strata,matrix=catalogue(cells,context,features)
            checked=context["exposure"]
            for i,cat in enumerate(B["CATEGORIES"]):
                for j,decimal in enumerate(B["RADII"]):
                    assert checked[cat]["distance_m"][str(decimal)]["near_grid_centres"]==int(matrix[:,i,j].sum())
            for origin,arms in sets[100].items():
                merged[origin]={arm:{policy:summarize(matrix,strata,np.array([grid_index[row.grid_id] for row in selected],dtype=int))
                                      for policy,selected in gates.items()} for arm,gates in arms.items()}
        chart=B["apply_to_chart"](visit,grids=cells)
        captured.append({"candidate_order_sha256":commitment,"science":locked["science"],"area_km2":locked["wet_cell_grid_area_km2"],
                         "chart_source_and_exposure":chart,"conditional_grid_draws":PLAY,"proximity_by_gate":merged,
                         "protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                         "written_candidate_or_feature_coordinates":0,"confirmed_return_attributions":0,
                         "formal_independently_scored_water_km2":0})
    S["run"](candidate_consumer=compare,grid_provider=G["apply_to_grid"])
    result,=captured
    return result


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE/"results.json")
    args=parser.parse_args()
    body=(json.dumps(run(),indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    args.output.write_bytes(body)
    print(sha256(body).hexdigest())
