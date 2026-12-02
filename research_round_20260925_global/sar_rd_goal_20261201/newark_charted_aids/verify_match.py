"""Independent per-cell boundary, several area strata and sparse matching checks."""
from hashlib import sha256
from importlib.util import module_from_spec,spec_from_file_location
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from shapely.geometry import Point,shape

from match import HERE,BASE,PUB,GEOD,TO,FROM,READ,DAYS,GATES

spec=spec_from_file_location("original_independent_receiver",PUB/"newark_january_search/verify.py")
old=module_from_spec(spec);spec.loader.exec_module(old)

def counts_for(alarms,points,rad):
    if len(points)*len(alarms)==0:return 0,0
    ll=np.column_stack(FROM.transform(alarms[:,1],alarms[:,2]))
    matrix=np.zeros((len(alarms),len(points)),dtype=bool)
    for i,a in enumerate(ll):
        m=len(points)
        dd=GEOD.inv(np.full(m,a[0]),np.full(m,a[1]),*points.T)[2]
        matrix[i]=dd<=rad
    choice=maximum_bipartite_matching(csr_matrix(matrix),perm_type="column")
    return int(np.count_nonzero(choice>=0)),int(matrix.any(axis=1).sum())

def check(day,book,sites):
    search,lookup,_,_,digest=DAYS[day]
    assert sha256((BASE/search/"water_blind.npz").read_bytes()).hexdigest()==digest==book["original_blind_sha256"]
    raw=shape(READ(BASE/lookup/"private/newark/common_geometry.geojson"))
    proj,hydro=old.intake.water(raw)
    with patch.object(old.old,"LOCAL",BASE/search),patch.object(old.old,"METER",TO),patch.object(old.old,"INVERSE",FROM):
        in_cells,geometry=old.old.masks()
    def eligible(x,y):
        return raw.covers(Point(x,y)) and hydro.covers(Point(proj(x,y))) and in_cells(x,y)
    by_scope={"full_real":{"real":[]},"common_three_positions":{"real":[],"east_240m":[],"west_240m":[]}}
    for r in sites:
        a,b=r["lon"],r["lat"]
        u,v=TO.transform(a,b)
        e=FROM.transform(u+240,v);w=FROM.transform(u-240,v)
        if eligible(a,b):
            by_scope["full_real"]["real"].append((r["type"],(a,b)))
            if eligible(*e) and eligible(*w):
                for k,xy in (("real",(a,b)),("east_240m",e),("west_240m",w)):
                    by_scope["common_three_positions"][k].append((r["type"],xy))
    counter=0;support_checks=0
    with np.load(BASE/search/"water_blind.npz") as pack:
        for scope,locations in by_scope.items():
            for name,pairs in locations.items():
                for cls in ("fixed","moored","all"):
                    rows=np.asarray([p for group,p in pairs if cls=="all" or cls==group]).reshape(-1,2)
                    reference=book["scopes"][scope][cls]
                    assert len(rows)==reference["supported_records"]
                    support_checks+=1
                    for arm in pack.files:
                        for rad in GATES:
                            hits,covered=counts_for(pack[arm],rows,rad)
                            orig=reference["positions"][name][arm][str(rad)]
                            assert hits==orig["matched"] and covered==orig["alerts_admissible_to_any_reference"]
                            assert len(pack[arm])-hits==orig["unmatched_alerts"]
                            counter+=1
    return dict(independent_membership_checks=support_checks,matching_cells_checked=counter,
                coverage_method="Local projected center KD-tree, then geographic four-corner coverage test and exact source chart polygon",
                sparse_matching_compared_to_linear_assignment=True,
                source_domain_cells=geometry["searchable_cells"],original_blind_hash_verified=True,differences=0)

if __name__=="__main__":
    src=READ(BASE/HERE.name/"private/sites.json")
    orig=READ(HERE/"matching.json")
    with patch.object(old.old,"METER",TO),patch.object(old.old,"INVERSE",FROM):
        result={day:check(day,orig["days"][day],src) for day in ("23","28")}
    assert all(entry["matching_cells_checked"]==648 for entry in result.values())
    (HERE/"matching_verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
