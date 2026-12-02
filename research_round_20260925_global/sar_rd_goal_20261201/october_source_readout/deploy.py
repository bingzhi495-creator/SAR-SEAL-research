"""Apply two focused-only learned readouts to a sealed October RD candidate bank."""

import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "candidate_suppression_scale"))
import external as ex
sys.path.insert(0, str(HERE.parent / "focused_source_consensus"))
from calibrate import apply
from score_stage import matching_graph, assign

DATA = ex.DATA
WORK = DATA / HERE.name
PREVIOUS = HERE.parent / "october_phase_consensus"
CAPS = {"low":56, "medium":280}
SOURCE = DATA / "focused_source_consensus" / "readout.json"
SOURCE_HASH = "3b596f00e30a8cd88a82d975efc0eddcb072dc85e5139a097817ac10db4aca2d"
MODELS = {"anchor_logit_cubic":.712481854655077,"consensus_logit":.7370957334886284}
OLD = .5868316292762756


def measure_features():
    earlier = ex.read(PREVIOUS / "blind.json")
    p = DATA / PREVIOUS.name / "ranked.npz"
    assert not earlier["used_reference"] and ex.sha(p) == earlier["sha256"]
    with np.load(p, allow_pickle=False) as z:
        base, mean, second = [z["all__" + k] for k in ("original","mean","second_highest")]
    lookup = {tuple(c):i for i,c in enumerate(base[:,:3])}
    assert len(lookup) == len(base) == 49696
    out = [base[:,3]]
    for arr in (mean,second):
        i = np.array([lookup[tuple(row)] for row in arr[:,:3]])
        assert len(np.unique(i)) == len(base) and np.array_equal(base[i,:3],arr[:,:3])
        x = np.empty(len(base))
        x[i] = arr[:,3]
        out.append(x)
    raw = np.column_stack(out)
    assert np.isfinite(raw).all() and (raw >= 0).all() and (raw <= 1).all()
    return base,raw,earlier


def freeze():
    assert ex.sha(SOURCE) == SOURCE_HASH
    doc = ex.read(SOURCE)
    assert not doc["uses_target_labels"]
    audit = doc["readouts"]["ensemble"]
    assert {k:audit["thresholds"][k] for k in MODELS} == MODELS
    base,raw,earlier = measure_features()
    scores = dict(original=raw[:,0], untrained_mean=raw[:,1])
    for head in MODELS:
        scores[head] = apply(raw,head,audit["models"][head])
    ranked = {}
    for head,values in scores.items():
        i = np.argsort(-values,kind="stable")
        ranked[head] = np.column_stack([base[i,:3],values[i]])
        assert np.array_equal(ranked[head][np.argsort(i),:3],base[:,:3])
    np.testing.assert_array_equal(ranked["original"],base)
    WORK.mkdir(parents=True,exist_ok=True)
    p = WORK / "scores.npz"
    np.savez_compressed(p,**ranked)
    ex.save(HERE/"blind.json",dict(sha256=ex.sha(p),prespecified_source_readout_sha256=SOURCE_HASH,
        source_only_training=True,source_date_split=doc["source_date_split"],used_references=False,
        candidate_positions=earlier["candidates"],area_km2=earlier["broad_area_km2"],caps=CAPS,
        source_thresholds=dict(original=OLD,untrained_mean=OLD,**MODELS),first_stage_receipt=earlier["sha256"]))


def score():
    lock = ex.read(HERE/"blind.json")
    assert not lock["used_references"] and lock["source_only_training"]
    p = WORK/"scores.npz"
    assert ex.sha(p) == lock["sha256"]
    refs = ex.ordinary_references("20241026")
    baseline = ex.read(PREVIOUS/"results.json")["models"]
    assert len(refs)==14
    results, sets = {}, {}
    with np.load(p,allow_pickle=False) as z:
        for method in z.files:
            a = z[method]
            edges,_ = matching_graph(a[:,:3],refs)
            cut = lock["source_thresholds"][method]
            table, positions = {}, {}
            for budget,n in {**CAPS, "source_threshold":int((a[:,3]>=cut).sum()),"full":len(a)}.items():
                prefix = {k:v for k,v in edges.items() if k[1]<n}
                assigned = {str(r):assign(a[:n,:3],prefix,len(refs),r,False) for r in ex.GATES}
                table[budget] = dict(alarms=n, by_radius_m={k:v[0] for k,v in assigned.items()})
                positions[budget] = assigned["200"][1]
            if method in ("original","untrained_mean"):
                assert table == baseline["all__original" if method == "original" else "all__mean"]
            results[method],sets[method]=table,positions
    overlap = {}
    for head in MODELS:
        overlap[head] = {}
        for budget in results[head]:
            a,b = sets["anchor_logit_cubic"][budget],sets[head][budget]
            overlap[head][budget]=dict(shared=len(a&b),anchor_only=len(a-b),new_only=len(b-a))
    ex.save(HERE/"results.json",dict(models=results,references=len(refs),
        area_km2=lock["area_km2"],source_anchor_overlap_200m=overlap,blind_sha256=ex.sha(HERE/"blind.json"),
        true_complete_ocean_precision=None,true_ocean_false_alarm_density=None))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","score"))
    (freeze if p.parse_args().stage=="freeze" else score)()
