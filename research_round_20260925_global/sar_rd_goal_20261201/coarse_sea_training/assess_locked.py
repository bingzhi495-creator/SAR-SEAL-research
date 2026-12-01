"""Evaluate the locked lists on the two already documented historical reference footprints."""
import hashlib
import sys

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.ops import unary_union
from train import CACHE,DATA,HERE,PROJECT,read,store

sys.path.insert(0,str(HERE.parent/"norway_focused_cnn"))
from extended_reference import fetch
from assess import admitted
sys.path.insert(0,str(PROJECT/"denmark_rd_blind_search"))
from associate import associate


def main():
    blind=read(HERE/"blind.json");file=CACHE/"blind.npz"
    assert blind["no_target_references_in_scan"] and blind["private_output_sha256"]==hashlib.sha256(file.read_bytes()).hexdigest()
    full,domains,request=fetch(PROJECT,DATA)
    orig,_,_=admitted(PROJECT,DATA,domains)
    assert len(orig)==3 and len(full)==4 and set(orig)<=set(full) and request["query_encloses_all_core_cells"]
    assert abs(unary_union(list(domains.values())).area/1.e6-blind["area_km2"])<1.e-8
    for ident in orig:
        assert set(orig[ident])<=set(full[ident])
        for g in orig[ident]:
            assert np.array_equal(orig[ident][g],full[ident][g])
    old=read(HERE.parent/"norway_focused_cnn/extended_reference.json")["matches"]
    counts={}
    with np.load(file,allow_pickle=False) as z:
        for key in z.files:
            arm,setting=key.split("__")
            a=z[key];n=len(a)
            assert n==blind["arms"][arm]["emitted"][setting]
            assert np.all(np.diff(a[:,1])<=0) and (n<=1 or not cKDTree(a[:,2:]).query_pairs(240.))
            for g in domains:
                points=a[a[:,0]==g]
                assert np.all(shapely.contains_xy(domains[g],points[:,2],points[:,3]))
            row={"n":n,"alarms_per_1000_km2":n*1000/blind["area_km2"]}
            for name,ref in (("full_measured_query",full),("initial_parent_query",orig)):
                outcome={}
                for radius in (120,200,240):
                    selected,_=associate(a[:,[0,2,3]],ref,radius)
                    hits=len(selected)
                    outcome[str(radius)]=dict(hits=hits,misses=len(ref)-hits,unmatched_alerts=n-hits)
                    if arm.startswith("centered_") and setting in ("low","medium") and name=="full_measured_query":
                        chan=arm.split("_")[1]
                        which={"low":"one_per_100","medium":"one_per_20"}[setting]
                        assert hits==old["true_"+chan+"/"+which]["matches_by_radius_m"][str(radius)]
                row[name]=outcome
            counts[key]=row
    store("results.json",dict(area_km2=blind["area_km2"],reference_counts={"full_measured_query":4,"initial_parent_query":3},
               different_dates=1,positions_frozen_before_lookup=True,area_denominator_and_counts_verified=True,
               original_budget_hits_reproduced=True,results=counts,true_alarm_precision=None,true_false_alarm_density=None,
               whole_sea_recall=None))


if __name__=="__main__":
    main()
