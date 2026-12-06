"""Replay a prelocked, selective aperture veto on independent OpenSAR author TEST windows."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent


def run(project,data):
    selective=runpy.run_path(str(PUBLIC/"west_mixed_aperture_selective_confirmation/study.py"))
    training=runpy.run_path(str(PUBLIC/"west_mixed_aperture_phase_transport/study.py"))
    author=runpy.run_path(str(PUBLIC/"opensar_test_frozen_spectral_readout/study.py"))
    library=runpy.run_path(str(PUBLIC/"opensar_test_vh_prefix_rd/study.py"))
    read=author["read_json"]
    lock_path=PUBLIC/"west_mixed_aperture_selective_confirmation/lock.json"
    models,cuts,lock=selective["lock_model"](project,data,training,read)
    assert lock==read(lock_path)
    cohorts=read(PUBLIC/"west_mixed_aperture_phase_transport/fit.json")["training_catalogue"]
    raw,annot,initial,source=author["public_inputs"](library)
    product=initial["mother_product"]
    assert all(product not in x["products"] for x in cohorts.values())
    assert all("20200126" not in k for k in cohorts)
    known,_=author["published_roles"](project,product)
    groups,_,_=author["examples"](raw,annot,initial,library,known)
    rows=groups["all_45_arrays"]
    labels=np.array([r[1] for r in rows])
    assert (int(labels.sum()),int((labels==0).sum()))==(11,16)
    out, selection={},{}
    for shift in (0,1):
        windows=[r[3][shift:shift+128,12:21] for r in rows]
        features={w:[training["feature_sets"](training["central"](x,w)) for x in windows] for w in (8,64)}
        assert all(x is not None for fs in features.values() for x in fs)
        out[str(shift)],selection[shift]={},{}
        for arm in selective["ARMS"]:
            p={}
            for w,fs in features.items():
                predictor,_,ships=models[w][arm]
                p[w]=selective["percent"](predictor(np.stack([t[arm] for t in fs])),ships)
            out[str(shift)][arm],selection[shift][arm]={},{}
            for policy,values in selective["policy_scores"](p[8],p[64]).items():
                out[str(shift)][arm][policy],selection[shift][arm][policy]={},{}
                for level,threshold in cuts[arm][64][policy].items():
                    ratio=values>=threshold
                    selection[shift][arm][policy][level]=ratio
                    out[str(shift)][arm][policy][str(level)]=dict(keep_ship=int((ratio&(labels==1)).sum()),
                         keep_nonship=int((ratio&(labels==0)).sum()),cut=threshold)
    stable = {}
    for arm,results in selection[0].items():
        stable[arm]={}
        for policy, rules in results.items():
            stable[arm][policy]={}
            for level, kept in rules.items():
                later=selection[1][arm][policy][level]
                stable[arm][policy][str(level)]=dict(ship_rejected_both=int((~kept&~later&(labels==1)).sum()),
                     nonship_rejected_both=int((~kept&~later&(labels==0)).sum()),
                     ship_changed=int(((kept!=later)&(labels==1)).sum()),
                     nonship_changed=int(((kept!=later)&(labels==0)).sum()))
    return dict(product=product,crops=45,ships=11,explicit_nonships=16,source_waveform=source,
        label_receipt=initial["labels"],source_lock_sha256=sha256(lock_path.read_bytes()).hexdigest(),
        outcomes=out,paired_across_windows=stable,formal_scored_km2=0,formal_confirmation_scored=False)


if __name__=="__main__":
    parser=ArgumentParser()
    for k in ("project","data","output"):
        parser.add_argument(k,type=Path)
    args=parser.parse_args()
    r=run(args.project.resolve(),args.data.resolve())
    args.output.write_bytes((json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("utf8"))
