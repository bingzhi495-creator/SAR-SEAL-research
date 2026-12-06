"""Recompute only geometry overlaps for April scored IW2 water. No echoes or AIS."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations
import argparse
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent


def run(chart):
    study=runpy.run_path(str(HERE/"study.py"))
    old=runpy.run_path(str(study["PRIOR"]/"study.py"))
    b27=runpy.run_path(str(study["STUDY27"]))
    n27=runpy.run_path(str(b27["GEOMETRY"]/"study.py"))
    prior=runpy.run_path(str(n27["ORIG"]/"study.py"))
    gate=runpy.run_path(str(study["GATE"]))
    transfer=runpy.run_path(str(b27["TRANSFER"]))
    nor=runpy.run_path(str(b27["BLIND"]))
    dan=runpy.run_path(str(prior["MEASURE"]/"measure_iw2.py"))
    src=dan["src"]
    original=src.read
    with patch.object(src,"read",lambda *a,**k:nor["retry"](original,*a,**k)):
        with ThreadPoolExecutor(max_workers=2) as pool:
            old_group=pool.submit(b27["geometry"], n27,dan,chart)
            _,sources,_,count=study["prepare"](old,b27,n27,dan,chart,transfer,nor,gate)
            n27p, prod27, group27, origin27, _, _=old_group.result()
        alive27=b27["qualify_plans"](dan,transfer,nor,n27p,prod27,group27,origin27)
    old_blind=study["read"](study["STUDY27"].with_name("blind.json"))
    if sum(len(q["bounds"]) for q in alive27.values())!=old_blind["conditional_grid_cells"]:
        raise ValueError("Original group27 fixed area does not reproduce")
    groups={g:set(v[1]) for g,v in sources.items()}
    if len(set.union(*groups.values())) != count:
        raise ValueError("New lock area does not reproduce")
    groups[27]=set(group27)
    old30_33=study["read"](Path(b27["TRANSFER"]).with_name("blind_transfer.json"))
    grids,lock=transfer["lock_grid"]()
    for g,q in grids.items():
        groups[g]=set(map(tuple,np.floor_divide(q,250)))
    pairs={ str(left)+"_"+str(right):len(groups[left]&groups[right])
            for left,right in combinations(sorted(groups),2)}
    old_union=set.union(*(groups[g] for g in (27,30,33)))
    fresh_union=groups[21]|groups[24]
    result=dict(
        operations_only_on_geometry=True,
        geometry_source_sha256=study["file_hash"](HERE/"study.py"),
        current_prelock_sha256=study["file_hash"](HERE/"prelock.json"),
        prior_group27_blind_sha256=study["file_hash"](study["STUDY27"].with_name("blind.json")),
        prior_group30_33_grid_sha256=lock,
        prior_group30_33_blind_sha256=study["file_hash"](Path(b27["TRANSFER"]).with_name("blind_transfer.json")),
        pairwise_same_cell_counts=pairs,
        by_group_cells={k:len(v) for k,v in groups.items()},
        previous_three_group_water_cells=len(old_union),
        added_two_group_water_cells=len(fresh_union-old_union),
        overlapping_previous_group_water_cells=len(fresh_union & old_union),
        combined_unique_water_cells=len(old_union|fresh_union),
        combined_unique_water_km2=len(old_union|fresh_union)*.0625,
        prior_candidate_or_truth_replayed=False)
    if any(len(groups[int(g)]) != v["number_full_native_range_cells"]
           for g,v in old30_33["by_burst"].items()):
        raise ValueError("Prior group30/33 detector coverage differs from fixed geometry")
    out=HERE/"overlap_receipt.json"
    out.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(result,sort_keys=True))


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("ordinary_public_ocean_json",type=Path)
    run(arg.parse_args().ordinary_public_ocean_json)
