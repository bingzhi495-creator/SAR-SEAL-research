"""Score fixed output configurations and audit where references gain or lose candidate centres."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import argparse
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from shapely.geometry import shape
from shapely.prepared import prep

from scan_stages import OUT,ROOT,read,save
sys.path.insert(0,str(ROOT/"early_dual_transfer"))
from experiment import geocode,mark_scene,metrics,reference_by_product,select,summarize

OPERATIONS=("baseline","zero100","zero300")
STAGES=("rpn","regressed","size_valid","floor_valid","nms_all","zero300","zero100","baseline")
TRANSITIONS=(("rpn","regressed"),("regressed","size_valid"),("size_valid","floor_valid"),
             ("size_valid","nms_all"),("floor_valid","floor_nms_all"),("floor_nms_all","baseline"),
             ("nms_all","zero300"),("zero300","zero100"),("zero100","baseline"))


def matched(ships,calls):
    points=np.array([p for _,p,_ in calls],dtype=float).reshape(-1,3)
    graph=cKDTree(ships).sparse_distance_matrix(cKDTree(points),200,output_type="coo_matrix").tocsr()
    # Matching treats structurally present edges, including exact coincidence, as valid.
    edges=csr_matrix((np.ones_like(graph.data),graph.indices,graph.indptr),shape=graph.shape)
    covered=set(np.flatnonzero(np.diff(edges.indptr)))
    max_pairs=int(np.sum(maximum_bipartite_matching(edges,perm_type="column")>=0))
    return covered,dict(before_cross_chip_dedup=len(calls),ships_with_proposal=len(covered),
                        one_to_one_upper_bound_before_dedup=max_pairs)


def measure(family,date):
    dest=OUT/family/date
    calibration=date=="20200706"
    if not calibration:
        lock=read(OUT/family/"selection.json")
        if not lock["chosen"]:
            return
    source=ROOT/"third_development_footprint/additional"/date/"private"
    signal=ROOT/"third_development_signal/additional"/date/"private/native"
    spec=read(source/"selection.json")
    s=spec["product"]
    footprints={v["properties"]["id"]:prep(shape(v["geometry"])) for v in read(source/"searchable.geojson")["features"]}
    scan=read(dest/"scan.json")
    assert set(spec["chart_ids"])==set(footprints) and len(footprints)==scan["charts"]
    result={}
    cuts=None if calibration else {lock["chosen"]:lock["thresholds"]}
    for coast in ("ne","gshhg"):
        water,=read(source/f"water_{coast}.geojson")["features"]
        areas={s:water["properties"]["area_km2"]}
        regs={s:prep(shape(water["geometry"]))}
        truth=reference_by_product(source/"source.csv",regs)[s]
        roles={s:Counter(k for k,_ in truth)}
        ships=np.array([p for k,p in truth if k=="ship"])
        bounds={}
        covered={}
        scored={}
        ceilings={}
        for stage in STAGES if calibration else (lock["chosen"],):
            args=SimpleNamespace(predictions=dest/"private"/(stage+".json"),format="projected",validation=signal,safe=ROOT/"engineering_local/safe_annotations")
            calls=geocode(args,regs,footprints,expected_charts=len(footprints)).get(s,[])
            if calibration:
                covered[stage],bounds[stage]=matched(ships,calls)
                if stage=="nms_all":
                    floored=[v for v in calls if v[0]>.005]
                    covered["floor_nms_all"],bounds["floor_nms_all"]=matched(ships,floored)
            if stage in OPERATIONS:
                marks,_=mark_scene(truth,calls)
                scored[stage]={s:marks}
                if calibration:
                    ceilings[stage]=metrics(Counter(k for _,k in marks),len(ships),areas[s],min(v for v,_ in marks) if marks else None)
        if cuts is None:
            cuts=select(areas,roles,scored)
            pick=next((v for v in OPERATIONS if cuts[v]["first80"] is not None),None)
            save(OUT/family/"selection.json",dict(chosen=pick,thresholds=cuts.get(pick) if pick else None,
                calibration_only="20200706, Natural Earth",lowest_cost_order=OPERATIONS))
        points=summarize(areas,roles,scored,cuts)
        if calibration:
            changes={a+"_to_"+b:dict(lost=len(covered[a]-covered[b]),gained=len(covered[b]-covered[a]),
                        retained=len(covered[a]&covered[b])) for a,b in TRANSITIONS}
            points.update(stage_bounds=bounds,coverage_changes=changes,lowest_emitted=ceilings)
        result[coast]=points
    save(dest/"scores.json",dict(family=family,date=date,charts=len(footprints),cases=result))
    print(family,date,read(OUT/family/"selection.json"),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family",choices=("early","expanded"))
    parser.add_argument("stage",choices=("calibrate","holdout"))
    a=parser.parse_args()
    measure(a.family,"20200706" if a.stage=="calibrate" else "20200719")
