"""Apply the earlier, unchanged historical association gates to two separately locked views."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
import shapely

from associate import DATA,DISTANCES,HERE,Transformer,associate,endpoint_times,polygons

LOCKS={"single_at_midpoint":"1add75bbe3cfbcd68c27463d335c08593335036c92190cf0ca5753c8476a9ac2",
       "mean_of_five":"cf0138d49d8cb99988b3b6e525af0386aeb6af7bebde5b1fe1f0551199da4034"}


def run(cache):
    source=HERE.parent/"phase_history_rd"
    plan=json.loads((source/"savannah_multiview.json").read_bytes())
    times=[datetime.fromisoformat(v["midpoint_utc"]) for v in plan["per_window"]]
    mid=json.loads((HERE/"reference_mid.json").read_bytes())
    stamp=datetime.fromisoformat(mid["phase_history_mid_utc"])
    prior=datetime.fromisoformat(json.loads((HERE/"reference_short.json").read_bytes())["phase_history_mid_utc"])
    assert len(times)==5 and plan["per_window"][2]["start_vector"]==27522
    assert abs((stamp-times[2]).total_seconds())<.000002
    assert plan["closed_broadcast"] and plan["unchanged_overlap"]
    refsrc=DATA/"anonymous_mid_reference.npz"
    domain,centers,geometry=polygons(cache)
    tree=cKDTree(centers);proj=Transformer.from_crs(4326,32617,always_xy=True)
    groups={};refs={}
    with np.load(refsrc,allow_pickle=False) as z:
        for name in ("bracket_60s","bracket_120s"):
            xy=np.column_stack(proj.transform(*z[name+"_ll"].T))
            chart=z[name+"_water"];valid=shapely.intersects_xy(domain,*xy.T)
            refs[name]=xy[valid]
            groups[name]=dict(inside_nominal=len(xy),inside_nominal_chart=int(chart.sum()),
                              inside_searched_cells=int(valid.sum()),inside_searched_and_point_chart=int((valid&chart).sum()),
                              endpoint_times_inside_cells=endpoint_times(z[name+"_offsets_s"][valid]))
    outputs={};check_count=0
    for method,digest in LOCKS.items():
        base=cache/method
        receipt=json.loads((source/f"savannah_{method}.json").read_bytes())
        path=base/"water_blind.npz"
        assert sha256(path.read_bytes()).hexdigest()==digest==receipt["positions_sha256"] and receipt["frozen_no_labels"]
        with np.load(cache/"water_domain.npz") as original,np.load(base/"water_domain.npz") as variant:
            assert set(original.files)==set(variant.files)
            assert all(np.array_equal(original[k],variant[k]) for k in original.files)
        assert receipt["n_water_centres_with_36_background"]==geometry["scoreable_cells"]
        scores={}
        with np.load(path,allow_pickle=False) as z:
            for arm in sorted(z.files):
                name,rule=arm.split("__");alarms=z[arm][:,1:]
                assert len(alarms)==receipt["alarms"][name][rule] and np.all(tree.query(alarms)[0]<1e-5)
                scores[arm]={}
                for mode,positions in refs.items():
                    scores[arm][mode]={}
                    for d in DISTANCES:
                        summary=associate(positions,alarms,d)
                        count=0
                        if len(positions) and len(alarms):
                            edges=np.array([[np.hypot(*(p-a))<=d for a in alarms] for p in positions])
                            count=int((maximum_bipartite_matching(csr_matrix(edges),perm_type="column")>=0).sum())
                        assert count==summary["matched"]
                        scores[arm][mode][str(d)]=summary
                        check_count+=1
        outputs[method]=dict(verified_blind_positions_sha256=digest,scores=scores)
    info=dict(common_geometry=geometry,all_original_mask_and_center_values_reproduced=True,
              common_reference_utc=mid["phase_history_mid_utc"],center_span_s=(times[-1]-times[0]).total_seconds(),
              middle_minus_earlier_single_window_center_s=(stamp-prior).total_seconds(),
              registered_time_rules=groups,settings=outputs,independently_verified_match_counts=check_count,
              treatment="Five short windows share one scene and one registered reference time. These are dependent views. The broader time gate is a sensitivity calculation.",
              precision=None,verified_false_alarm_rate=None)
    (HERE/"multi_association.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("cache",type=Path)
    run(p.parse_args().cache)
