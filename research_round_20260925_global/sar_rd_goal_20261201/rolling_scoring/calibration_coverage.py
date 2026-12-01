"""Bound July 6 attainable recall from every emitted candidate centre before duplicate suppression."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from shapely.geometry import shape
from shapely.prepared import prep

from run import ROOT,OUT,load,save
sys.path.insert(0,str(ROOT))
from score_ground import geocode,reference_by_product,mark_scene


def check(family):
    evidence=ROOT/"third_development_footprint/additional/20200706/private"
    signal=ROOT/"third_development_signal/additional/20200706/private"
    proposal=signal/"early.json" if family=="early" else ROOT/"rolling_origin/private/calibration_boxes.json"
    pieces={r["properties"]["id"]:prep(shape(r["geometry"])) for r in load(evidence/"searchable.geojson")["features"]}
    report={}
    for coast in ("ne","gshhg"):
        sea,=load(evidence/f"water_{coast}.geojson")["features"]
        s=sea["properties"]["product"]
        regions={s:prep(shape(sea["geometry"]))}
        calls=geocode(SimpleNamespace(predictions=proposal,format="projected",validation=signal/"native",
            safe=ROOT/"engineering_local/safe_annotations"),regions,pieces,expected_charts=68).get(s,[])
        truth=reference_by_product(evidence/"source.csv",regions)[s]
        ships=[p for k,p in truth if k=="ship"]
        tree=cKDTree(ships)
        rr,cc=[],[]
        for i,(_,position,_) in enumerate(calls):
            neighbor=tree.query_ball_point(position,200)
            rr.extend([i]*len(neighbor))
            cc.extend(neighbor)
        graph=csr_matrix((np.ones(len(rr),np.int8),(rr,cc)),shape=(len(calls),len(ships)))
        match=maximum_bipartite_matching(graph,perm_type="row")
        hits=int(np.count_nonzero(match!=-1))
        report[coast]=dict(ships=len(ships),emitted_sea_proposals_before_dedup=len(calls),
            ships_with_candidate_within_200m=len(set(cc)),maximum_one_to_one_pairs_before_dedup=hits,
            minimum_pairs_for_80pct=int(np.ceil(.8*len(ships))))
        score_root=OUT/family/"private/20200706"
        groups={}
        for method,ranks in (("original",proposal),("vh",score_root/"vh.json"),("dual",score_root/"dual.json")):
            pred=geocode(SimpleNamespace(predictions=ranks,format="projected",validation=signal/"native",
                safe=ROOT/"engineering_local/safe_annotations"),regions,pieces,expected_charts=68).get(s,[])
            marks,_=mark_scene(truth,pred)
            top=max((v for v,k in marks if k!="ignored"),default=None)
            groups[method]=dict(Counter(k for v,k in marks if v==top and k!="ignored"))
        report[coast]["first_scored_nonignored_tie_group"]=groups
    save(OUT/family/"calibration_candidate_coverage.json",report)
    print(family,report)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family",choices=("early","expanded"))
    check(cli.parse_args().family)
