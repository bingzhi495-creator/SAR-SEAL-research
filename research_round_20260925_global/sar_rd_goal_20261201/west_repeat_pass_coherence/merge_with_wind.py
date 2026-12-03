"""Replay a fixed hard coherence veto with the separately July-locked wind score."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

import probe

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
sys.path.insert(0,str(PUBLIC/"west_wind_conditioned_tail"))
import evaluate as wind

ARM="catalogue_real_weather"


def score(candidates,scope,fitted,shots,width,coherence_cut):
    for arm in range(len(probe.OFFSET_M)):
        rank={}
        for day,(calls,graph,listed,penalty,*_) in fitted.items():
            source,_,active,values=shots[day,scope]
            np.testing.assert_array_equal(calls,source)
            first=calls[:,0]>=probe.ORIGINAL_HIGH
            np.testing.assert_array_equal(calls[first],active)
            available=(values>0).all(axis=1)
            gate=np.zeros(len(calls),bool)
            gate[first]=available & (values[:,arm]>=coherence_cut)
            changed=calls.copy()
            changed[:,0]-=width*penalty["real_weather"]
            output=changed[~listed & ~gate & (changed[:,0]>=probe.ORIGINAL_HIGH)]
            rank[day]=graph.mark(output)
        estimates=wind.engine.rank_inputs(rank)
        n,area=candidates
        yield wind.engine.earlier_score.snapshot(estimates,probe.ORIGINAL_HIGH,n,area)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("--output",type=Path,default=HERE/"fusion_wind.json")
    a=p.parse_args()
    project,data=a.project,a.data
    lock=wind.HERE/"lock.json"
    pinned=wind.engine.audit.read(lock)
    rows,_=wind.archive_weather(project/"engineering_local/train_labels.tar.zst")
    models,training=wind.fit(project,data,rows)
    assert training==pinned["training"]
    width=pinned["calibrated"][ARM]["selected"]["width"]
    assert width==.5 and probe.MIN_COH==60
    early_shots,early_receipt=probe.sample(data,project,days=wind.EARLY,cap_tiles=16)
    early={d:wind.score_frame(project,data,d,"full",rows[d],models) for d in wind.EARLY}
    calibrate=wind.engine.EXPECTED_TRAIN_AND_LOCK
    early_value=list(score(calibrate,"full",early,early_shots,width,probe.MIN_COH))
    late_shots,late_receipt=probe.sample(data,project)
    late_value={}
    for scope,(area,n) in wind.engine.SCOPES.items():
        frames={d:wind.score_frame(project,data,d,scope,rows[d],models) for d in wind.LATE}
        late_value[scope]=list(score((n,area),scope,frames,late_shots,width,probe.MIN_COH))
    union_record=dict(analysis_after_both_development_replays=True,wind_width=width,coherence_min=probe.MIN_COH/100.,
                      wind_lock_signature=sha256(lock.read_bytes()).hexdigest(),
                      early=early_value,late=late_value,
                      receipt={"early":early_receipt,"late":late_receipt},
                      formal_confirmation_scored=False)
    wind.engine.save(a.output,union_record)


if __name__=="__main__":
    main()
