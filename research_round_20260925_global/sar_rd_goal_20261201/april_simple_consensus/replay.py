"""Test the arithmetic and order-statistic readouts on the same April candidate set."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"candidate_suppression_scale"))
import external as ex
from score_stage import assign,matching_graph

CACHE=ex.DATA/HERE.name
SOURCE=ex.DATA/"april_source_readout"
ARMS=("original","mean","second_highest")
OLD=0.5868316292762756


def freeze():
    reg=ex.read(HERE.parent/"april_source_readout/blind.json")
    assert not reg["uses_target_reference"] and reg["source_thresholds"]["old_probability"]==OLD
    fp=SOURCE/"features.npy"
    assert ex.sha(fp)==reg["feature_sha256"] and ex.sha(SOURCE/"ranked.npz")==reg["sha256"]
    features=np.load(fp,allow_pickle=False)
    with np.load(SOURCE/"ranked.npz",allow_pickle=False) as ar:
        original=ar["old_probability"]
    assert np.isfinite(features).all() and features.shape==(83638,3)
    np.testing.assert_array_equal(original[:,3],features[:,0])
    arrays={}
    for j,k in enumerate(ARMS):
        order=np.argsort(-features[:,j],kind="stable")
        arrays[k]=np.column_stack((original[order,:3],features[order,j]))
    np.testing.assert_array_equal(arrays["original"],original)
    CACHE.mkdir(exist_ok=True,parents=True)
    file=CACHE/"ranked.npz"
    np.savez_compressed(file,**arrays)
    ex.save(HERE/"blind.json",dict(uses_reference=False,sha256=ex.sha(file),upstream_feature_sha256=reg["feature_sha256"],
                votes=reg["vote_counts"],candidates=len(original),area_km2=reg["area_km2"],fixed_threshold=OLD,
                budgets=reg["budgets"],at_threshold={k:int((a[:,3]>=OLD).sum()) for k,a in arrays.items()}))


def assess():
    reg=ex.read(HERE/"blind.json")
    path=CACHE/"ranked.npz"
    assert ex.sha(path)==reg["sha256"] and not reg["uses_reference"]
    ref=ex.ordinary_references("20240403")
    results,identities,positions={},{},{}
    earlier=ex.read(HERE.parent/"april_staggered_cnn/results.json")["methods"]["union"]
    with np.load(path,allow_pickle=False) as inp:
        for k in ARMS:
            a=inp[k]
            graph,_=matching_graph(a[:,:3],ref)
            cuts=dict(**reg["budgets"],source_threshold=reg["at_threshold"][k],full=len(a))
            results[k],identities[k],positions[k]={},{},{}
            for mode,n in cuts.items():
                sub={i:d for i,d in graph.items() if i[1]<n}
                m={str(g):assign(a[:n,:3],sub,len(ref),g,False) for g in ex.GATES}
                stats={g:x[0] for g,x in m.items()}
                results[k][mode]=dict(alarms=n,by_radius_m=stats)
                identities[k][mode]={g:x[1] for g,x in m.items()}
                if mode!="full":
                    positions[k][mode]=set(map(tuple,a[:n,:3]))
                for val in stats.values():
                    assert val["matches"]+val["misses"]==34 and val["matches"]+val["unassociated"]==n
                if k=="original":
                    assert stats==earlier[mode]["by_radius_m"] and n==earlier[mode]["alarms"]
                if mode=="full":
                    assert all(stats[g]["matches"]==earlier[mode]["by_radius_m"][g]["matches"] for g in stats)
    overlap={}
    for k in ARMS[1:]:
        overlap[k]={}
        for mode in cuts:
            matched={}
            for g in map(str,ex.GATES):
                base,new=(identities[b][mode][g] for b in ("original",k))
                unique=all(results[b][mode]["by_radius_m"][g]["ambiguous_matched_identity_count"]==0 for b in ("original",k))
                matched[g]=dict(common=len(base&new),old_only=len(base-new),new_only=len(new-base),neither=len(ref)-len(base|new),
                                matched_reference_sets_unique=unique)
            overlap[k][mode]=dict(shared_positions=(len(a) if mode=="full" else len(positions[k][mode]&positions["original"][mode])),
                                  matched=matched)
    ex.save(HERE/"results.json",dict(eligible_references=len(ref),blind_sha256=ex.sha(HERE/"blind.json"),methods=results,
            overlap_with_original=overlap,original_all_sets_reproduced=True,full_ocean_precision=None,full_ocean_false_alarm_density=None))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("freeze","assess"))
    (freeze if parser.parse_args().stage=="freeze" else assess)()
